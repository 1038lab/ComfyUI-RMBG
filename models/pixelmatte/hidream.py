import contextlib
import copy
import io
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH_SIZE = 32
NOISE_SCALE = 8.0
POSITION_ORIGIN = 4096
NUM_SEGMENTS = 3


def _backbone_modules():
    assert os.environ.get("USE_BF16_ROPE", "0") in ("", "0"), "USE_BF16_ROPE must be unset or 0"
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.utils import logging as hf_logging

    ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope_parameters)
    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity(hf_logging.CRITICAL)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            from .third_party.hidream import qwen3_vl_transformers as Q
            from .third_party.hidream import utils as U
    finally:
        hf_logging.set_verbosity(prev_verbosity)
    if Q._flash_attn_func is None:
        Q._flash_attn_func = _attention
    return Q, U


def _default_rope_parameters(config=None, device=None, seq_len=None, **kwargs):
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * getattr(config, "partial_rotary_factor", 1.0))
    theta = getattr(config, "rope_theta", None) or (getattr(config, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
    return inv_freq, 1.0


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False, **_):
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if k.shape[1] != q.shape[1]:
        reps = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(reps, dim=1)
        v = v.repeat_interleave(reps, dim=1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal).transpose(1, 2)


def patchify(img: torch.Tensor, p: int = PATCH_SIZE) -> torch.Tensor:
    b, c, h, w = img.shape
    return img.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)


def unpatchify(seq: torch.Tensor, rows: int, cols: int, p: int = PATCH_SIZE) -> torch.Tensor:
    b, _, d = seq.shape
    c = d // (p * p)
    return seq.reshape(b, rows, cols, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, rows * p, cols * p)


class _NoVisionTower(nn.Module):
    def forward(self, *args, **kwargs):
        raise RuntimeError("HiDreamMatting does not use a vision tower")


class _PrecomputedPromptEmbedding(nn.Module):
    def __init__(self, prompt_embeds: torch.Tensor):
        super().__init__()
        self.register_buffer("prompt_embeds", prompt_embeds, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.prompt_embeds.to(device=input_ids.device).expand(input_ids.shape[0], -1, -1)


class LayerShift(nn.Module):
    def __init__(self, num_layers: int, hidden_size: int):
        super().__init__()
        self.shift = nn.Parameter(torch.zeros(num_layers, hidden_size))

    @staticmethod
    def token_mask(trimap: torch.Tensor, patch_size: int) -> torch.Tensor:
        unknown = (trimap.float().abs() < 0.9).float()
        return (F.avg_pool2d(unknown, patch_size) > 0).flatten(1).unsqueeze(-1)


class HiDreamMatting(nn.Module):
    def __init__(self, backbone: nn.Module, prompt_ids: torch.Tensor):
        super().__init__()
        rot = backbone.language_model.rotary_emb
        rot.original_inv_freq = rot.original_inv_freq.detach().clone().float()
        backbone.visual = _NoVisionTower()
        self.backbone = backbone
        self.prompt_ids = prompt_ids.reshape(1, -1).long().cpu()
        self.layer_shift = LayerShift(len(self.blocks), backbone.config.text_config.hidden_size)
        self._layouts = {}
        self._shift_mask = None
        for index, block in enumerate(self.blocks):
            block.mlp.register_forward_pre_hook(self._shift_hook(index))

    def set_precomputed_prompt_embeds(self, prompt_embeds: torch.Tensor):
        self.backbone.language_model.embed_tokens = _PrecomputedPromptEmbedding(prompt_embeds)

    @property
    def blocks(self) -> nn.ModuleList:
        return self.backbone.language_model.layers

    def _shift_hook(self, index: int):
        def hook(module, args):
            mask = self._shift_mask
            if mask is None:
                return None
            h = args[0]
            t, n = self.prompt_ids.shape[1], mask.shape[1]
            shift_vec = self.layer_shift.shift[index].to(device=h.device, dtype=h.dtype)
            shifted = h[:, t:t + n] + (shift_vec * mask.to(device=h.device, dtype=h.dtype))
            return (torch.cat([h[:, :t], shifted, h[:, t + n:]], 1),) + tuple(args[1:])
        return hook

    def _layout(self, rows: int, cols: int, device):
        key = (rows, cols, str(device))
        if key not in self._layouts:
            _, U = _backbone_modules()
            cfg = self.backbone.config
            ids, n = self.prompt_ids, rows * cols
            t = ids.shape[1]
            picture = torch.full((1, n), cfg.image_token_id, dtype=ids.dtype)
            picture[0, 0] = cfg.vision_start_token_id
            pos, _ = U.get_rope_index_fix_point(
                1, cfg.image_token_id, cfg.video_token_id, cfg.vision_start_token_id,
                input_ids=torch.cat([ids, picture], -1),
                image_grid_thw=torch.tensor([[1, rows, cols]], dtype=torch.int64),
                video_grid_thw=None,
                attention_mask=None,
                skip_vision_start_token=[1],
                fix_point=POSITION_ORIGIN,
            )
            matte = pos[:, :, t:]
            step = torch.tensor([1, 0, 0], dtype=pos.dtype).view(3, 1, 1)
            pos = torch.cat([pos[:, :, :t]] + [matte + k * step for k in range(NUM_SEGMENTS)], -1)
            types = torch.zeros((1, t + NUM_SEGMENTS * n), dtype=ids.dtype)
            types[0, t - 1:] = 1
            self._layouts[key] = (ids.to(device), pos.to(device), types.to(device))
        return self._layouts[key]

    def forward(self, x: torch.Tensor, image: torch.Tensor, trimap: torch.Tensor, sigma: float = 1.0, layer_shift: bool = True):
        B, C, H, W = x.shape
        p = PATCH_SIZE
        assert C == 3 and H % p == 0 and W % p == 0, f"height and width must be multiples of {p}, got {H} x {W}"
        rows, cols = H // p, W // p
        n = rows * cols
        ids, pos, types = self._layout(rows, cols, x.device)
        t = ids.shape[1]
        dtype = self.backbone.x_embedder.proj1.weight.dtype
        tokens = torch.cat([patchify(x), patchify(image), patchify(trimap.expand(-1, 3, -1, -1))], 1).to(dtype)
        timestep = torch.full((B,), 1.0 - float(sigma), device=x.device)
        self._shift_mask = LayerShift.token_mask(trimap, p) if layer_shift else None
        try:
            out = self.backbone(
                input_ids=ids.expand(B, -1),
                position_ids=pos.expand(-1, B, -1),
                vinputs=tokens,
                timestep=timestep,
                token_types=types.expand(B, -1),
                use_flash_attn=True,
            )
        finally:
            self._shift_mask = None
        return unpatchify(out.x_pred[:, t:t + n], rows, cols)


def build_hidream_matting(config: dict) -> HiDreamMatting:
    Q, _ = _backbone_modules()
    cfg = Q.Qwen3VLConfig.from_dict(copy.deepcopy(config["backbone"]))
    with torch.device("meta"):
        backbone = Q.Qwen3VLModel._from_config(cfg, attn_implementation="sdpa")
    backbone.language_model.rotary_emb = Q.Qwen3VLTextRotaryEmbedding(config=backbone.language_model.config)
    return HiDreamMatting(backbone, torch.tensor(config["prompt_ids"]))

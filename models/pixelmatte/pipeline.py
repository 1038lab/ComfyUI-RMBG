from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from .quant import attach_block_offload, replace_linear_with_fp8
from .refiner import HighPassRefiner
from .trimap import BACKGROUND, FOREGROUND, normalize_trimap


def _working_size(width: int, height: int, short_side: int, multiple: int, max_long_side: int = 0):
    scale = short_side / min(width, height)
    if max_long_side and max(width, height) * scale > max_long_side:
        scale = max_long_side / max(width, height)
    return max(multiple, round(height * scale / multiple) * multiple), max(multiple, round(width * scale / multiple) * multiple)


class PixelMattePipeline:
    def __init__(self, model, refiner, config: dict, device, dtype=torch.bfloat16, low_vram: bool = False):
        self.model = model
        self.refiner = refiner
        self.config = config
        self.device = torch.device(device)
        self.dtype = dtype
        self.low_vram = low_vram
        self.prompt_embeds = None
        self._offload_handles = []

    @classmethod
    def from_single_file(cls, safetensors_path: str, device, low_vram: bool = False, config_path: str = None):
        st_path = Path(safetensors_path)
        load_device = "cpu" if low_vram else str(device)
        with safe_open(str(st_path), framework="pt", device=load_device) as f:
            metadata = f.metadata() or {}
            state = {k: f.get_tensor(k) for k in f.keys()}

        sibling_cfg = st_path.parent / "config.json"
        if "config" in metadata:
            config = json.loads(metadata["config"])
        elif config_path and Path(config_path).is_file():
            config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        elif sibling_cfg.is_file():
            config = json.loads(sibling_cfg.read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Missing PixelMatte config metadata in {st_path}")

        model_sd = {k[6:]: v for k, v in state.items() if k.startswith("model.")}
        refiner_sd = {k[8:]: v for k, v in state.items() if k.startswith("refiner.")}
        prompt_embeds = state.get("prompt_embeds", None)

        backbone_type = config["backbone_type"]
        if backbone_type == "hidream-o1":
            from .hidream import build_hidream_matting
            model = build_hidream_matting(config)
            if prompt_embeds is not None and "backbone.language_model.embed_tokens.weight" not in model_sd:
                model.set_precomputed_prompt_embeds(prompt_embeds)
        elif backbone_type == "prx":
            from .prx import build_prx_matting
            model = build_prx_matting(config)
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type!r}")

        replace_linear_with_fp8(model, model_sd)
        model.load_state_dict(model_sd, strict=True, assign=True)
        model.eval()

        r = config["refiner"]
        refiner = HighPassRefiner(r["channels"], tuple(r["dilations"]), r["sigma"], r["amplitude"])
        refiner.load_state_dict(refiner_sd, strict=True)
        refiner.eval()

        exec_device = torch.device(device)
        if exec_device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        pipe = cls(model, refiner, config, exec_device, dtype=dtype, low_vram=low_vram)
        if backbone_type == "prx" and prompt_embeds is not None:
            pipe.prompt_embeds = prompt_embeds.to(exec_device)

        if low_vram and exec_device.type == "cuda":
            pipe._offload_handles = attach_block_offload(model, model.blocks, exec_device)
            refiner.to("cpu")
        else:
            model.to(exec_device)
            refiner.to(exec_device)

        return pipe

    def release(self):
        for h in self._offload_handles:
            h.remove()
        self._offload_handles = []
        self.model = None
        self.refiner = None
        self.prompt_embeds = None

    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image,
        trimap,
        seed: int = 42,
        refine: bool = True,
        layer_shift: bool = True,
        max_long_side: int = 0,
    ) -> np.ndarray:
        cfg, dev = self.config, self.device
        image = image.convert("RGB")
        W0, H0 = image.size
        tri = normalize_trimap(trimap)
        if tri.shape != (H0, W0):
            tri = np.asarray(Image.fromarray(tri).resize((W0, H0), Image.NEAREST))
        p = cfg["patch_size"]
        H, W = _working_size(W0, H0, cfg["resolution"], p, max_long_side)

        def _to_tensor(arr):
            return torch.from_numpy(np.asarray(arr).copy()).to(dev)

        rgb = _to_tensor(image.resize((W, H), Image.BILINEAR)).permute(2, 0, 1)[None].float() / 255 * 2 - 1
        tri_in = _to_tensor(Image.fromarray(tri).resize((W, H), Image.NEAREST))[None, None].float() / 255 * 2 - 1
        noise = torch.randn((1, 3, H, W), generator=torch.Generator("cpu").manual_seed(seed)) * cfg["noise_scale"]

        autocast_ctx = torch.autocast(dev.type, dtype=self.dtype) if dev.type in ("cuda", "mps") else nullcontext()
        with autocast_ctx:
            kwargs = {} if self.prompt_embeds is None else {"prompt_embeds": self.prompt_embeds}
            x0 = self.model(noise.to(dev), rgb, tri_in, sigma=1.0, layer_shift=layer_shift, **kwargs).float()
        alpha = ((x0.mean(1, keepdim=True) + 1) / 2).clamp(0, 1)

        if (H, W) != (H0, W0):
            if cfg.get("downscale", "bilinear") == "area" and H >= H0 and W >= W0:
                alpha = F.interpolate(alpha, size=(H0, W0), mode="area")
            else:
                alpha = F.interpolate(alpha, size=(H0, W0), mode="bilinear", align_corners=False)
            alpha = alpha.clamp(0, 1)

        tri_full = _to_tensor(tri)[None, None]
        if refine:
            offload_refiner = self.low_vram and dev.type == "cuda"
            if offload_refiner:
                self.refiner.to(dev)
            try:
                rgb_full = _to_tensor(image).permute(2, 0, 1)[None].float() / 255 * 2 - 1
                sign = (tri_full == FOREGROUND).float() - (tri_full == BACKGROUND).float()
                alpha = self.refiner(rgb_full.contiguous(memory_format=torch.channels_last), sign, alpha)
            finally:
                if offload_refiner:
                    self.refiner.to("cpu")

        alpha = torch.where(tri_full == BACKGROUND, torch.zeros_like(alpha), alpha)
        alpha = torch.where(tri_full == FOREGROUND, torch.ones_like(alpha), alpha)
        return alpha[0, 0].float().cpu().numpy()

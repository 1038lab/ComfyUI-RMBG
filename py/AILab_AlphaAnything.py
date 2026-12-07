import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

import folder_paths
import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.utils
import node_helpers
import nodes

from AILab_utils import color_format, process_mask, unload_model as release_model

folder_paths.add_model_folder_path("rmbg", os.path.join(folder_paths.models_dir, "RMBG"))

HF_REPO = "WLuLi/AlphaAnything"
EXTRACTION_PREFIX = "Extract the object described by the text, preserving fine details and transparency:"
DEFAULT_PROMPT = "the main foreground subject"
QWEN_EDIT_LLAMA_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, texture, objects, background), "
    "then explain how the user's text instruction should alter or modify the image. "
    "Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate."
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
ADAPTER_FILES = ("adapter_config.json", "pytorch_lora_weights.safetensors", "alpha_decoder.safetensors")

ADAPTER_CHOICES = {
    "FLUX.2 Klein 9B - Image to RGBA (i2rgba)": "flux2_klein_base_9b_i2rgba",
    "FLUX.2 Klein 9B - Text to RGBA (t2rgba)": "flux2_klein_base_9b_t2rgba",
    "Qwen-Image-Edit 2511 - Image to RGBA (i2rgba)": "qwen_image_edit_2511_i2rgba",
    "Qwen-Image 2512 - Text to RGBA (t2rgba)": "qwen_image_2512_t2rgba",
}
DEFAULT_ADAPTER = "FLUX.2 Klein 9B - Image to RGBA (i2rgba)"


def _ensure_adapter_files(adapter_dir: str) -> str:
    for root in folder_paths.get_folder_paths("rmbg"):
        candidate = os.path.join(root, "AlphaAnything", adapter_dir)
        if all(os.path.isfile(os.path.join(candidate, filename)) for filename in ADAPTER_FILES):
            return candidate

    alpha_root = os.path.join(folder_paths.models_dir, "RMBG", "AlphaAnything")
    target_dir = os.path.join(alpha_root, adapter_dir)
    os.makedirs(target_dir, exist_ok=True)
    for filename in ADAPTER_FILES:
        if not os.path.isfile(os.path.join(target_dir, filename)):
            hf_hub_download(
                repo_id=HF_REPO,
                filename=f"{adapter_dir}/{filename}",
                local_dir=alpha_root,
            )
    return target_dir


def _group_count(channels: int, maximum: int = 32) -> int:
    for groups in range(min(int(channels), int(maximum)), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _spatial_resize_nearest_5d(value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    batch, channels, frames, height, width = value.shape
    if (height, width) == tuple(size):
        return value
    flat = value.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
    flat = F.interpolate(flat, size=size, mode="nearest-exact")
    return flat.reshape(batch, frames, channels, *size).permute(0, 2, 1, 3, 4)


def ea_score_to_alpha(score: torch.Tensor) -> torch.Tensor:
    coordinate = ((score.float() + 1.0) * 0.5).clamp(0.0, 1.0)
    return torch.sin(coordinate * (math.pi / 2.0)).square()


class RGBToAlphaLoCon(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, rank: int, alpha: float, dropout: float = 0.0) -> None:
        super().__init__()
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Conv3d(in_channels, rank, kernel_size=1, bias=False)
        self.lora_B = nn.Conv3d(rank, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), bias=False)

    def forward(self, rgb_feature: torch.Tensor) -> torch.Tensor:
        return self.lora_B(self.lora_A(self.dropout(rgb_feature))) * self.scaling


class AlphaResBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.norm2 = nn.GroupNorm(groups, channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = self.conv1(F.silu(self.norm1(value)))
        residual = self.conv2(self.dropout(F.silu(self.norm2(residual))))
        return value + residual


class AlphaInit(nn.Module):
    def __init__(self, rgb_channels: int, alpha_channels: int) -> None:
        super().__init__()
        self.proj = nn.Conv3d(rgb_channels, alpha_channels, kernel_size=1)
        self.norm = nn.GroupNorm(_group_count(alpha_channels), alpha_channels)
        self.spatial = nn.Conv3d(alpha_channels, alpha_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, rgb_feature: torch.Tensor) -> torch.Tensor:
        return self.spatial(F.silu(self.norm(self.proj(rgb_feature))))


class RGBToAlphaCrossAttention(nn.Module):
    def __init__(self, alpha_channels: int, rgb_channels: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = alpha_channels // heads
        self.alpha_norm = nn.GroupNorm(_group_count(alpha_channels), alpha_channels)
        self.rgb_norm = nn.GroupNorm(_group_count(rgb_channels), rgb_channels)
        self.to_q = nn.Conv2d(alpha_channels, alpha_channels, kernel_size=1)
        self.to_k = nn.Conv2d(rgb_channels, alpha_channels, kernel_size=1)
        self.to_v = nn.Conv2d(rgb_channels, alpha_channels, kernel_size=1)
        self.to_out = nn.Conv2d(alpha_channels, alpha_channels, kernel_size=1)

    def _tokens(self, value: torch.Tensor) -> torch.Tensor:
        batch_frames, _, height, width = value.shape
        value = value.flatten(2).transpose(1, 2).contiguous()
        return value.reshape(batch_frames, height * width, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, alpha: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        batch, alpha_channels, frames, height, width = alpha.shape
        rgb_channels = rgb.shape[1]
        alpha_2d = alpha.permute(0, 2, 1, 3, 4).reshape(batch * frames, alpha_channels, height, width)
        rgb_2d = rgb.permute(0, 2, 1, 3, 4).reshape(batch * frames, rgb_channels, height, width)
        query = self._tokens(self.to_q(self.alpha_norm(alpha_2d)))
        norm_rgb = self.rgb_norm(rgb_2d)
        key = self._tokens(self.to_k(norm_rgb))
        value = self._tokens(self.to_v(norm_rgb))
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = self.to_out(attended.permute(0, 1, 3, 2).reshape(batch * frames, alpha_channels, height, width))
        return alpha + attended.reshape(batch, frames, alpha_channels, height, width).permute(0, 2, 1, 3, 4)


class LearnedAlphaUpsample(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, value: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return self.conv(_spatial_resize_nearest_5d(value, size))


class _AlphaInjectionStage(nn.Module):
    def __init__(
        self,
        out_channels: int,
        rgb_feature_channels: list[int],
        injection_rank: int,
        injection_alpha: float,
        dropout: float,
        res_blocks: int,
        injection_gate_init: float,
    ) -> None:
        super().__init__()
        self.injections = nn.ModuleList([
            RGBToAlphaLoCon(rgb_c, out_channels, injection_rank, alpha=injection_alpha, dropout=dropout)
            for rgb_c in rgb_feature_channels
        ])
        self.injection_normalization = 1.0 / math.sqrt(len(self.injections))
        self.injection_gate = nn.Parameter(torch.tensor(injection_gate_init, dtype=torch.float32))
        self.blocks = nn.ModuleList([AlphaResBlock(out_channels, dropout=dropout) for _ in range(res_blocks)])

    def inject(self, alpha: torch.Tensor, rgb_feature: torch.Tensor, index: int) -> torch.Tensor:
        contrib = self.injections[index](rgb_feature)
        scale = self.injection_gate.to(device=contrib.device, dtype=contrib.dtype) * self.injection_normalization
        return alpha + contrib * scale


class AlphaDecoderStage(_AlphaInjectionStage):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        rgb_feature_channels: list[int],
        injection_rank: int,
        injection_alpha: float,
        dropout: float,
        res_blocks: int,
        learned_upsample: bool,
        injection_gate_init: float,
    ) -> None:
        super().__init__(
            out_channels,
            rgb_feature_channels,
            injection_rank,
            injection_alpha,
            dropout,
            res_blocks,
            injection_gate_init,
        )
        if in_channels == out_channels:
            self.transition: nn.Module = nn.Identity()
        else:
            self.transition = nn.Conv3d(in_channels, out_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.upsample = LearnedAlphaUpsample(out_channels) if learned_upsample else None

    def begin(self, alpha: torch.Tensor) -> torch.Tensor:
        return self.transition(alpha)

    def finish(self, alpha: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            alpha = block(alpha)
        return alpha

    def forward_upsample(self, alpha: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        if self.upsample is None:
            return alpha
        return self.upsample(alpha, size)


class AlphaMidStage(_AlphaInjectionStage):
    def __init__(
        self,
        channels: int,
        rgb_feature_channels: list[int],
        injection_rank: int,
        injection_alpha: float,
        dropout: float,
        res_blocks: int,
        attention_heads: int,
        injection_gate_init: float,
    ) -> None:
        super().__init__(
            channels,
            rgb_feature_channels,
            injection_rank,
            injection_alpha,
            dropout,
            res_blocks,
            injection_gate_init,
        )
        self.cross_attention = RGBToAlphaCrossAttention(channels, rgb_feature_channels[-1], heads=attention_heads)

    def finish(self, alpha: torch.Tensor, final_rgb_feature: torch.Tensor) -> torch.Tensor:
        alpha = self.blocks[0](alpha)
        alpha = self.cross_attention(alpha, final_rgb_feature)
        for block in self.blocks[1:]:
            alpha = block(alpha)
        return alpha


class EAScoreHead(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.input = nn.Conv3d(in_channels, hidden_channels, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.blocks = nn.ModuleList([AlphaResBlock(hidden_channels, dropout=dropout) for _ in range(2)])
        self.output = nn.Conv3d(hidden_channels, 1, kernel_size=(1, 3, 3), padding=(0, 1, 1))

    def forward(self, alpha: torch.Tensor) -> torch.Tensor:
        alpha = self.input(alpha)
        for block in self.blocks:
            alpha = block(alpha)
        return self.output(alpha)


class BlockTriangularAlphaDecoder(nn.Module):
    def __init__(
        self,
        conv_in_channels: int,
        mid_rgb_channels: list[int],
        up_rgb_channels: list[list[int]],
        up_has_upsample: list[bool],
        config: dict,
    ) -> None:
        super().__init__()
        stage_channels = [int(v) for v in config.get("stage_channels", [256, 256, 192, 128, 96])]
        stage_gates = [float(v) for v in config.get("injection_stage_gates", [1.0, 0.75, 0.5, 0.25, 0.25])]
        injection_rank = int(config.get("injection_rank", 64))
        injection_alpha = float(config.get("injection_alpha", injection_rank))
        dropout = float(config.get("dropout", 0.0))
        res_blocks = int(config.get("res_blocks_per_stage", 2))
        attention_heads = int(config.get("attention_heads", 8))
        head_channels = int(config.get("head_channels", 128))

        self.alpha_init = AlphaInit(int(conv_in_channels), stage_channels[0])
        self.mid_stage = AlphaMidStage(
            stage_channels[0],
            mid_rgb_channels,
            injection_rank=injection_rank,
            injection_alpha=injection_alpha,
            dropout=dropout,
            res_blocks=res_blocks,
            attention_heads=attention_heads,
            injection_gate_init=stage_gates[0],
        )
        self.up_stages = nn.ModuleList()
        prev_channels = stage_channels[0]
        for out_channels, rgb_channels, has_upsample, gate_init in zip(
            stage_channels[1:], up_rgb_channels, up_has_upsample, stage_gates[1:], strict=True
        ):
            self.up_stages.append(
                AlphaDecoderStage(
                    prev_channels,
                    out_channels,
                    rgb_channels,
                    injection_rank=injection_rank,
                    injection_alpha=injection_alpha,
                    dropout=dropout,
                    res_blocks=res_blocks,
                    learned_upsample=has_upsample,
                    injection_gate_init=gate_init,
                )
            )
            prev_channels = out_channels
        self.ea_score_head = EAScoreHead(stage_channels[-1], head_channels, dropout=dropout)


def _inspect_flux2_decoder(decoder: nn.Module) -> tuple[int, list[int], list[list[int]], list[bool]]:
    conv_in_ch = int(decoder.conv_in.out_channels)
    mid_ch = [int(decoder.mid.block_1.out_channels), int(decoder.mid.block_2.out_channels)]
    up_ch: list[list[int]] = []
    up_has_upsample: list[bool] = []
    for i_level in reversed(range(decoder.num_resolutions)):
        level = decoder.up[i_level]
        up_ch.append([int(block.out_channels) for block in level.block])
        up_has_upsample.append(i_level != 0)
    return conv_in_ch, mid_ch, up_ch, up_has_upsample


def _inspect_qwen_decoder(decoder: nn.Module) -> tuple[int, list[int], list[list[int]], list[bool]]:
    conv_in_ch = int(decoder.conv1.out_channels)
    mid_ch = [int(layer.out_dim) for layer in decoder.middle if hasattr(layer, "out_dim")]
    up_ch: list[list[int]] = []
    up_has_upsample: list[bool] = []
    stage_channels: list[int] = []
    for layer in decoder.upsamples:
        if hasattr(layer, "mode") and hasattr(layer, "resample"):
            up_ch.append(stage_channels)
            up_has_upsample.append(True)
            stage_channels = []
        elif hasattr(layer, "out_dim"):
            stage_channels.append(int(layer.out_dim))
    if stage_channels:
        up_ch.append(stage_channels)
        up_has_upsample.append(False)
    return conv_in_ch, mid_ch, up_ch, up_has_upsample


def _decode_rgba_flux2(first_stage: nn.Module, alpha_decoder: BlockTriangularAlphaDecoder, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.sqrt(
        comfy.model_management.cast_to(first_stage.bn.running_var.view(1, -1, 1, 1), dtype=z.dtype, device=z.device)
        + first_stage.bn_eps
    )
    m = comfy.model_management.cast_to(first_stage.bn.running_mean.view(1, -1, 1, 1), dtype=z.dtype, device=z.device)
    z = z * s + m
    pi, pj = first_stage.ps
    b, c_all, h, w = z.shape
    c = c_all // (pi * pj)
    z = z.reshape(b, c, pi, pj, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * pi, w * pj)

    value = first_stage.post_quant_conv(z) if first_stage.post_quant_conv is not None else z
    decoder = first_stage.decoder
    rgb = decoder.conv_in(value)
    alpha = alpha_decoder.alpha_init(rgb.contiguous().unsqueeze(2))

    rgb = decoder.mid.block_1(rgb, None)
    alpha = alpha_decoder.mid_stage.inject(alpha, rgb.contiguous().unsqueeze(2), 0)
    rgb = decoder.mid.attn_1(rgb)
    rgb = decoder.mid.block_2(rgb, None)
    rgb_5d = rgb.contiguous().unsqueeze(2)
    alpha = alpha_decoder.mid_stage.inject(alpha, rgb_5d, 1)
    alpha = alpha_decoder.mid_stage.finish(alpha, rgb_5d)

    for stage_idx, i_level in enumerate(reversed(range(decoder.num_resolutions))):
        level = decoder.up[i_level]
        alpha_stage = alpha_decoder.up_stages[stage_idx]
        alpha = alpha_stage.begin(alpha)
        for block_idx, block in enumerate(level.block):
            rgb = block(rgb, None)
            if len(level.attn) > 0:
                rgb = level.attn[block_idx](rgb)
            alpha = alpha_stage.inject(alpha, rgb.contiguous().unsqueeze(2), block_idx)
        alpha = alpha_stage.finish(alpha)
        if i_level != 0:
            rgb = level.upsample(rgb)
            alpha = alpha_stage.forward_upsample(alpha, (int(rgb.shape[-2]), int(rgb.shape[-1])))

    rgb = decoder.conv_out(F.silu(decoder.norm_out(rgb)))
    if getattr(decoder, "tanh_out", False):
        rgb = torch.tanh(rgb)
    score = alpha_decoder.ea_score_head(alpha)[:, :, 0]
    return rgb.clamp(-1.0, 1.0), score


def _decode_rgba_qwen(first_stage: nn.Module, alpha_decoder: BlockTriangularAlphaDecoder, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if z.ndim == 4:
        z = z.unsqueeze(2)
    value = first_stage.conv2(z)
    decoder = first_stage.decoder
    rgb = decoder.conv1(value)
    alpha = alpha_decoder.alpha_init(rgb)

    mid_idx = 0
    for layer in decoder.middle:
        rgb = layer(rgb)
        if hasattr(layer, "out_dim"):
            alpha = alpha_decoder.mid_stage.inject(alpha, rgb, mid_idx)
            mid_idx += 1
    alpha = alpha_decoder.mid_stage.finish(alpha, rgb)

    stage_idx = 0
    res_idx = 0
    alpha_stage = alpha_decoder.up_stages[stage_idx]
    alpha = alpha_stage.begin(alpha)
    for layer in decoder.upsamples:
        if hasattr(layer, "mode") and hasattr(layer, "resample"):
            alpha = alpha_stage.finish(alpha)
            rgb = layer(rgb)
            alpha = alpha_stage.forward_upsample(alpha, (int(rgb.shape[-2]), int(rgb.shape[-1])))
            stage_idx += 1
            res_idx = 0
            alpha_stage = alpha_decoder.up_stages[stage_idx]
            alpha = alpha_stage.begin(alpha)
        else:
            rgb = layer(rgb)
            if hasattr(layer, "out_dim"):
                alpha = alpha_stage.inject(alpha, rgb, res_idx)
                res_idx += 1
    alpha = alpha_stage.finish(alpha)

    rgb = decoder.head(rgb)[:, :, 0]
    score = alpha_decoder.ea_score_head(alpha)[:, :, 0]
    return rgb.clamp(-1.0, 1.0), score


def _inject_lora_alpha(lora_sd: dict[str, torch.Tensor], lora_alpha: float) -> dict[str, torch.Tensor]:
    alpha_tensor = torch.tensor(float(lora_alpha), dtype=torch.float32)
    out = dict(lora_sd)
    for key in lora_sd:
        if key.endswith(".lora_A.weight"):
            alpha_key = f"{key.removesuffix('.lora_A.weight')}.alpha"
            if alpha_key not in out:
                out[alpha_key] = alpha_tensor
    return out


def _resize_image(image: torch.Tensor, width: int, height: int, mode: str) -> torch.Tensor:
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, mode, "disabled").movedim(1, -1)


def _fit_area_size(width: int, height: int, target_area: int, multiple: int) -> tuple[int, int]:
    scale = math.sqrt(float(target_area) / float(max(1, width * height)))
    tw = max(multiple, int(round(width * scale / multiple)) * multiple)
    th = max(multiple, int(round(height * scale / multiple)) * multiple)
    return tw, th


def _unload_diffusion_model(model) -> None:
    for loaded in list(comfy.model_management.current_loaded_models):
        if loaded.model is model:
            loaded.model_unload()
            try:
                comfy.model_management.current_loaded_models.remove(loaded)
            except ValueError:
                pass


def _apply_qwen_cfg_norm(model):
    if not hasattr(model, "set_model_sampler_post_cfg_function"):
        return model
    patched = model.clone()

    def cfg_norm(args):
        cond_p = args["cond_denoised"]
        pred_text_ = args["denoised"]
        norm_full_cond = torch.norm(cond_p, dim=1, keepdim=True)
        norm_pred_text = torch.norm(pred_text_, dim=1, keepdim=True)
        scale = (norm_full_cond / (norm_pred_text + 1e-8)).clamp(min=0.0, max=1.0)
        return pred_text_ * scale

    patched.set_model_sampler_post_cfg_function(cfg_norm)
    return patched


class AILab_AlphaAnything:
    def __init__(self) -> None:
        self._cached_key = None
        self._cached_decoder = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Base diffusion model from Load Diffusion Model (FLUX.2 Klein 9B Base/4-step, Qwen-Image-2512, or Qwen-Image-Edit-2511)."}),
                "clip": ("CLIP", {"tooltip": "Matching text encoder from Load CLIP (type='flux2' with qwen_3_8b for FLUX.2 Klein, or type='qwen_image' with qwen_2.5_vl_7b for Qwen-Image)."}),
                "vae": ("VAE", {"tooltip": "Matching VAE from Load VAE (flux2-vae.safetensors for FLUX.2 Klein, or qwen_image_vae.safetensors for Qwen-Image)."}),
                "adapter": (list(ADAPTER_CHOICES.keys()), {"default": DEFAULT_ADAPTER, "tooltip": "Official AlphaAnything adapter matching your base model and task (i2rgba extracts transparent layers from image; t2rgba generates RGBA from prompt)."}),
                "prompt": ("STRING", {"default": DEFAULT_PROMPT, "multiline": True, "tooltip": "For i2rgba: describe the subject or layer to extract (official extraction prefix is added automatically). For t2rgba: describe the transparent asset to generate."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Input image for Image-to-RGBA (i2rgba) extraction. Leave disconnected for Text-to-RGBA (t2rgba)."}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100, "step": 1, "tooltip": "Sampling steps (use 4 for FLUX.2 Klein 9B 4-step; 20-50 for FLUX.2 Klein Base 9B or Qwen-Image)."}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 20.0, "step": 0.1, "tooltip": "CFG guidance scale (use 1.0 for FLUX.2 Klein 9B 4-step; 4.0 for FLUX.2 Klein Base 9B or Qwen-Image)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "tooltip": "Random seed for sampling."}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16, "tooltip": "Output width for Text-to-RGBA (t2rgba). Ignored in i2rgba mode, which preserves input image aspect ratio."}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16, "tooltip": "Output height for Text-to-RGBA (t2rgba). Ignored in i2rgba mode, which preserves input image aspect ratio."}),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05, "tooltip": "Multiplier on top of the adapter's calibrated LoRA alpha/rank scaling (1.0 matches official inference)."}),
                "mask_blur": ("INT", {"default": 0, "min": 0, "max": 64, "step": 1, "tooltip": "Gaussian blur radius for softening mask edges."}),
                "mask_offset": ("INT", {"default": 0, "min": -64, "max": 64, "step": 1, "tooltip": "Expand (positive) or shrink (negative) the mask boundary in pixels."}),
                "invert_output": ("BOOLEAN", {"default": False, "tooltip": "Invert the output alpha mask."}),
                "unload_model": ("BOOLEAN", {"default": True, "tooltip": "Unload the diffusion model and alpha decoder from VRAM after execution."}),
                "background": (["Alpha", "Color"], {"default": "Alpha", "tooltip": "Output format: Alpha for transparent RGBA image, or Color to composite against background_color."}),
                "background_color": ("COLORCODE", {"default": "#222222", "tooltip": "Hex background color used when background mode is set to Color."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("IMAGE", "MASK", "MASK_IMAGE")
    FUNCTION = "process"
    CATEGORY = "🧪AILab/🧽RMBG"

    def _get_alpha_decoder(
        self, first_stage: nn.Module, backbone: str, vae_cfg: dict, decoder_path: str, device: torch.device, dtype: torch.dtype
    ) -> BlockTriangularAlphaDecoder:
        cache_key = (decoder_path, backbone)
        if self._cached_key != cache_key or self._cached_decoder is None:
            if backbone == "flux2_klein":
                conv_in_ch, mid_ch, up_ch, up_has_upsample = _inspect_flux2_decoder(first_stage.decoder)
            else:
                conv_in_ch, mid_ch, up_ch, up_has_upsample = _inspect_qwen_decoder(first_stage.decoder)
            module = BlockTriangularAlphaDecoder(conv_in_ch, mid_ch, up_ch, up_has_upsample, vae_cfg)
            module.load_state_dict(load_file(decoder_path, device="cpu"), strict=True)
            module.requires_grad_(False).eval()
            self._cached_key = cache_key
            self._cached_decoder = module
        return self._cached_decoder.to(device=device, dtype=dtype)

    def _patch_model(self, model, local_dir: str, config: dict, adapter_dir: str, strength_model: float):
        if strength_model == 0.0:
            return model
        lora_path = os.path.join(local_dir, "pytorch_lora_weights.safetensors")
        lora_alpha = float(config.get("lora", {}).get("alpha", 128))
        lora_sd = _inject_lora_alpha(load_file(lora_path, device="cpu"), lora_alpha)
        lora_sd = comfy.lora_convert.convert_lora(lora_sd)
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        loaded = comfy.lora.load_lora(lora_sd, key_map, log_missing=False)
        base_model = config.get("base_model", "")
        if not loaded:
            raise RuntimeError(
                f"AlphaAnything adapter '{adapter_dir}' does not match the connected MODEL. Expected base model: {base_model}."
            )
        new_model = model.clone()
        patched = new_model.add_patches(loaded, strength_model)
        if not patched:
            raise RuntimeError(
                f"AlphaAnything adapter '{adapter_dir}' failed to patch the connected MODEL. Expected base model: {base_model}."
            )
        return new_model

    def _prepare_item(
        self,
        backbone: str,
        task: str,
        final_prompt: str,
        clip,
        vae,
        image,
        idx: int,
        width: int,
        height: int,
    ):
        if task == "image_to_rgba":
            single_img = image[idx:idx + 1][..., :3]
            orig_h, orig_w = int(single_img.shape[1]), int(single_img.shape[2])
            tw, th = _fit_area_size(orig_w, orig_h, 1024 * 1024, 16)
            resized = single_img if (orig_w, orig_h) == (tw, th) else _resize_image(single_img, tw, th, "lanczos")
            ref_latent = vae.encode(resized)

            if backbone == "flux2_klein":
                positive = clip.encode_from_tokens_scheduled(clip.tokenize(final_prompt))
                negative = clip.encode_from_tokens_scheduled(clip.tokenize(""))
            else:
                vw, vh = _fit_area_size(orig_w, orig_h, 384 * 384, 1)
                img_vl = _resize_image(single_img, vw, vh, "area")
                image_prompt = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
                positive = clip.encode_from_tokens_scheduled(
                    clip.tokenize(image_prompt + final_prompt, images=[img_vl], llama_template=QWEN_EDIT_LLAMA_TEMPLATE)
                )
                negative = clip.encode_from_tokens_scheduled(
                    clip.tokenize(image_prompt + " ", images=[img_vl], llama_template=QWEN_EDIT_LLAMA_TEMPLATE)
                )

            positive = node_helpers.conditioning_set_values(positive, {"reference_latents": [ref_latent]}, append=True)
            negative = node_helpers.conditioning_set_values(negative, {"reference_latents": [ref_latent]}, append=True)
        else:
            tw = max(256, (int(width) // 16) * 16)
            th = max(256, (int(height) // 16) * 16)
            orig_w, orig_h = tw, th
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(final_prompt))
            negative = clip.encode_from_tokens_scheduled(clip.tokenize(" "))

        latent_shape = [1, 128, th // 16, tw // 16] if backbone == "flux2_klein" else [1, 16, 1, th // 8, tw // 8]
        latent = {"samples": torch.zeros(latent_shape, device=comfy.model_management.intermediate_device())}
        return positive, negative, latent, orig_w, orig_h

    def _postprocess_item(
        self,
        rgb: torch.Tensor,
        score: torch.Tensor,
        task: str,
        orig_w: int,
        orig_h: int,
        mask_blur: int,
        mask_offset: int,
        invert_output: bool,
        background: str,
        bg: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb_01 = ((rgb.float() + 1.0) * 0.5).clamp(0.0, 1.0).cpu()
        alpha_01 = ea_score_to_alpha(score).clamp(0.0, 1.0).cpu()

        if task == "image_to_rgba" and (rgb_01.shape[-2], rgb_01.shape[-1]) != (orig_h, orig_w):
            rgb_01 = F.interpolate(rgb_01, size=(orig_h, orig_w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            alpha_01 = F.interpolate(alpha_01, size=(orig_h, orig_w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)

        rgb_01 = rgb_01.permute(0, 2, 3, 1)
        alpha_01 = alpha_01.squeeze(1)

        if invert_output:
            alpha_01 = 1.0 - alpha_01
        if mask_blur > 0 or mask_offset != 0:
            mask_pil = Image.fromarray((alpha_01[0].numpy() * 255.0).round().astype(np.uint8), mode="L")
            mask_pil = process_mask(mask_pil, invert_output=False, mask_blur=mask_blur, mask_offset=mask_offset)
            alpha_01 = torch.from_numpy(np.asarray(mask_pil, dtype=np.float32) / 255.0).unsqueeze(0)

        alpha_3d = alpha_01.unsqueeze(-1)
        if background == "Alpha":
            img_out = torch.cat([rgb_01, alpha_3d], dim=-1)
        else:
            img_out = (rgb_01 * alpha_3d + bg * (1.0 - alpha_3d)).clamp(0.0, 1.0)
        return img_out, alpha_01, alpha_3d.repeat(1, 1, 1, 3)

    def process(
        self,
        model,
        clip,
        vae,
        adapter,
        prompt=DEFAULT_PROMPT,
        image=None,
        steps=4,
        cfg=1.0,
        seed=0,
        width=1024,
        height=1024,
        strength_model=1.0,
        mask_blur=0,
        mask_offset=0,
        invert_output=False,
        unload_model=True,
        background="Alpha",
        background_color="#222222",
    ):
        vae.throw_exception_if_invalid()
        first_stage = vae.first_stage_model
        adapter_dir = ADAPTER_CHOICES[adapter]

        if adapter_dir.startswith("flux2_"):
            if not (hasattr(first_stage, "bn") and first_stage.bn is not None and hasattr(first_stage.decoder, "up")):
                raise RuntimeError(
                    "AlphaAnything FLUX.2 Klein adapter requires FLUX.2 VAE (flux2-vae.safetensors, 128 latent channels), "
                    "not FLUX.1 ae.sft or Qwen VAE."
                )
            decode_fn = _decode_rgba_flux2
        else:
            if not (hasattr(first_stage, "conv2") and hasattr(first_stage.decoder, "upsamples")):
                raise RuntimeError("AlphaAnything Qwen-Image adapter requires Qwen-Image VAE (qwen_image_vae.safetensors).")
            decode_fn = _decode_rgba_qwen

        if adapter_dir.endswith("_i2rgba") and image is None:
            raise RuntimeError(
                f"Adapter '{adapter}' requires an input IMAGE. Connect Load Image to the 'image' socket, "
                "or switch adapter to a Text to RGBA (t2rgba) option."
            )

        local_dir = _ensure_adapter_files(adapter_dir)
        with open(os.path.join(local_dir, "adapter_config.json"), "r", encoding="utf-8") as f:
            config = json.load(f)

        backbone = config["backbone"]
        task = config["task"]
        text = (prompt or "").strip() or DEFAULT_PROMPT
        if task == "image_to_rgba" and not text.startswith(EXTRACTION_PREFIX):
            final_prompt = f"{EXTRACTION_PREFIX} {text}"
        else:
            final_prompt = text

        patched_model = self._patch_model(model, local_dir, config, adapter_dir, strength_model)
        if backbone in ("qwen_image", "qwen_image_edit") and cfg > 1.0:
            patched_model = _apply_qwen_cfg_norm(patched_model)
        decoder_path = os.path.join(local_dir, "alpha_decoder.safetensors")

        bg = None
        if background != "Alpha":
            hex_color = color_format(background_color).lstrip("#")
            bg = torch.tensor(
                [int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4)],
                dtype=torch.float32,
            ).view(1, 1, 1, 3)

        out_images = []
        out_masks = []
        out_mask_images = []
        sampled_items = []
        batch_count = image.shape[0] if task == "image_to_rgba" else 1

        try:
            for idx in range(batch_count):
                positive, negative, latent, orig_w, orig_h = self._prepare_item(
                    backbone, task, final_prompt, clip, vae, image, idx, width, height
                )
                sampled = nodes.common_ksampler(
                    patched_model, seed + idx, steps, cfg, "euler", "simple", positive, negative, latent, denoise=1.0
                )[0]["samples"]

                if backbone == "flux2_klein" and sampled.ndim == 5:
                    sampled = sampled[:, :, 0]
                elif backbone != "flux2_klein" and sampled.ndim == 4:
                    sampled = sampled.unsqueeze(2)
                sampled_items.append((sampled.detach().cpu(), orig_w, orig_h))

            if unload_model:
                _unload_diffusion_model(patched_model)
                comfy.model_management.soft_empty_cache()

            memory_required = vae.memory_used_decode(sampled_items[0][0].shape, vae.vae_dtype) * 2.5 + 2 * 1024 * 1024 * 1024
            comfy.model_management.load_models_gpu(
                [vae.patcher], memory_required=memory_required, force_full_load=vae.disable_offload
            )
            alpha_module = self._get_alpha_decoder(
                first_stage, backbone, config["vae_alpha_adapter"], decoder_path, vae.device, vae.vae_dtype
            )

            for sampled_cpu, orig_w, orig_h in sampled_items:
                with torch.inference_mode():
                    sample = sampled_cpu.to(device=vae.device, dtype=vae.vae_dtype)
                    rgb, score = decode_fn(first_stage, alpha_module, sample)

                img_out, alpha_01, mask_img = self._postprocess_item(
                    rgb, score, task, orig_w, orig_h, mask_blur, mask_offset, invert_output, background, bg
                )
                out_images.append(img_out)
                out_masks.append(alpha_01)
                out_mask_images.append(mask_img)

            return (torch.cat(out_images, dim=0), torch.cat(out_masks, dim=0), torch.cat(out_mask_images, dim=0))
        finally:
            if unload_model:
                _unload_diffusion_model(patched_model)
                release_model(self, "_cached_decoder")
                self._cached_key = None


NODE_CLASS_MAPPINGS = {
    "AILab_AlphaAnything": AILab_AlphaAnything,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_AlphaAnything": "AlphaAnything (RMBG)",
}

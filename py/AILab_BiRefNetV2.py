import os
import torch
import numpy as np
from PIL import Image

import folder_paths
import comfy.model_management
from huggingface_hub import hf_hub_download

from AILab_utils import (
    clean_vram,
    process_mask,
    apply_background_color,
    tensor2pil,
    pil2tensor,
)

folder_paths.add_model_folder_path("rmbg", os.path.join(folder_paths.models_dir, "RMBG"))

BIREFNET_V2_REPO = "1038lab/BiRefNet-v2"
BIREFNET_V2_CACHE_DIR = "BiRefNet-v2"

MODEL_CONFIG = {
    "BiRefNet-v2-DIS5K": {
        "filename": "birefnet_v2_dis5k.safetensors",
        "alt_filenames": ["birefnet_v2_dis5k_bf16.safetensors"],
    },
    "BiRefNet-v2-Lite-DIS5K": {
        "filename": "birefnet_v2_lite_dis5k.safetensors",
        "alt_filenames": ["birefnet_v2_lite_dis5k_bf16.safetensors"],
    },
    "BiRefNet-v2-COD": {
        "filename": "birefnet_v2_cod.safetensors",
        "alt_filenames": ["birefnet_v2_cod_bf16.safetensors"],
    },
    "BiRefNet-v2-HRSOD": {
        "filename": "birefnet_v2_hrsod.safetensors",
        "alt_filenames": ["birefnet_v2_hrsod_bf16.safetensors"],
    },
}


def _refine_foreground(pil_img: Image.Image, mask_img: Image.Image, radius: int = 45) -> Image.Image:
    import cv2

    img_f = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    alpha = np.asarray(mask_img.convert("L"), dtype=np.float32) / 255.0
    a = alpha[..., None]
    k = radius * 2 + 1
    mean_a = cv2.blur(a, (k, k))[..., None]
    mean_ia = cv2.blur(img_f * a, (k, k))
    fg = np.clip(mean_ia / np.maximum(mean_a, 1e-4), 0.0, 1.0)
    blended = fg * (1.0 - a) + img_f * a
    return Image.fromarray((np.clip(blended, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")


def _unload_bg_model(bg_model):
    if bg_model is None:
        return
    patcher = getattr(bg_model, "patcher", None)
    if patcher is not None:
        for loaded in list(comfy.model_management.current_loaded_models):
            if loaded.model is patcher:
                loaded.model_unload()
                try:
                    comfy.model_management.current_loaded_models.remove(loaded)
                except ValueError:
                    pass
    model = getattr(bg_model, "model", None)
    if model is not None and hasattr(model, "to"):
        try:
            model.to("cpu")
        except Exception:
            pass


def _resolve_model_path(model_name: str) -> str:
    cfg = MODEL_CONFIG[model_name]
    filename = cfg["filename"]
    candidates = [filename] + cfg.get("alt_filenames", [])

    rmbg_dir = os.path.join(folder_paths.models_dir, "RMBG", BIREFNET_V2_CACHE_DIR)
    for name in candidates:
        local_path = os.path.join(rmbg_dir, name)
        if os.path.isfile(local_path):
            return local_path

    if "background_removal" in folder_paths.folder_names_and_paths:
        for name in candidates:
            existing = folder_paths.get_full_path("background_removal", name)
            if existing and os.path.isfile(existing):
                return existing

    os.makedirs(rmbg_dir, exist_ok=True)
    return hf_hub_download(
        repo_id=BIREFNET_V2_REPO,
        filename=filename,
        local_dir=rmbg_dir,
    )


def _load_birefnet_v2(ckpt_path: str):
    try:
        from comfy.bg_removal_model import load as load_bg_removal_model
        import comfy.background_removal.birefnet_v2  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "BiRefNet V2 requires a newer version of ComfyUI with native BiRefNet V2 support. "
            "Please update ComfyUI and try again."
        ) from e

    bg_model = load_bg_removal_model(ckpt_path)
    if bg_model is None:
        raise RuntimeError(
            f"Failed to load BiRefNet V2 model from: {ckpt_path}. "
            "The model file may be incomplete/corrupted or your ComfyUI core needs an update."
        )
    return bg_model


class AILab_BiRefNetV2:
    def __init__(self):
        self.bg_model = None
        self.current_model = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Input image batch for BiRefNet V2 background removal."}),
                "model": (list(MODEL_CONFIG.keys()), {"default": "BiRefNet-v2-DIS5K", "tooltip": "Select the BiRefNet V2 model variant (DIS5K general, Lite fast, COD camouflaged, HRSOD high-res subject)."}),
            },
            "optional": {
                "process_res": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 32, "tooltip": "Square processing resolution (multiple of 32). 1024 for standard use, higher for fine details."}),
                "sensitivity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Adjust matte detection strength (lower values boost semi-transparent foreground)."}),
                "mask_blur": ("INT", {"default": 0, "min": 0, "max": 64, "step": 1, "tooltip": "Gaussian blur radius for softening mask edges."}),
                "mask_offset": ("INT", {"default": 0, "min": -64, "max": 64, "step": 1, "tooltip": "Expand (positive) or shrink (negative) the mask boundary in pixels."}),
                "invert_output": ("BOOLEAN", {"default": False, "tooltip": "Invert the output mask."}),
                "refine_foreground": ("BOOLEAN", {"default": False, "tooltip": "Fast foreground color estimation to remove edge color fringes."}),
                "unload_model": ("BOOLEAN", {"default": False, "tooltip": "Unload the BiRefNet V2 model from VRAM after execution."}),
                "background": (["Alpha", "Color"], {"default": "Alpha", "tooltip": "Output format: Alpha for transparent PNG, or Color to composite against background."}),
                "background_color": ("COLORCODE", {"default": "#222222", "tooltip": "Hex background color used when background mode is set to Color."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("IMAGE", "MASK", "MASK_IMAGE")
    FUNCTION = "process"
    CATEGORY = "🧪AILab/🧽RMBG"

    def _reset_model(self):
        if self.bg_model is not None:
            _unload_bg_model(self.bg_model)
            self.bg_model = None
            self.current_model = None

    def _ensure_model(self, model_name: str):
        if self.bg_model is not None and self.current_model == model_name:
            return self.bg_model
        if self.bg_model is not None:
            self._reset_model()
            clean_vram()
        ckpt_path = _resolve_model_path(model_name)
        self.bg_model = _load_birefnet_v2(ckpt_path)
        self.current_model = model_name
        return self.bg_model

    def process(
        self,
        image,
        model="BiRefNet-v2-DIS5K",
        process_res=1024,
        sensitivity=1.0,
        mask_blur=0,
        mask_offset=0,
        invert_output=False,
        refine_foreground=False,
        unload_model=False,
        background="Alpha",
        background_color="#222222",
    ):
        res = max(256, min(4096, (int(process_res) // 32) * 32))
        processed_images = []
        processed_masks = []

        try:
            bg_model = self._ensure_model(model)
            rgb_batch = image[..., :3]
            with torch.no_grad():
                raw_masks = bg_model.encode_image(rgb_batch, image_size=res)

            for idx in range(image.shape[0]):
                pil_img = tensor2pil(rgb_batch[idx:idx + 1]).convert("RGB")
                matte = raw_masks[idx].detach().cpu().float()
                if sensitivity < 1.0:
                    matte = matte * (2.0 - sensitivity)
                matte_np = (matte.numpy() * 255.0).clip(0, 255).astype(np.uint8)
                mask_img = Image.fromarray(matte_np, mode="L")
                if mask_img.size != pil_img.size:
                    mask_img = mask_img.resize(pil_img.size, Image.LANCZOS)
                mask_img = process_mask(mask_img, invert_output, mask_blur, mask_offset)

                mask_tensor = torch.from_numpy(np.array(mask_img, dtype=np.float32) / 255.0).unsqueeze(0)
                processed_masks.append(mask_tensor)

                fg_img = _refine_foreground(pil_img, mask_img) if refine_foreground else pil_img
                composed = apply_background_color(fg_img, mask_img, background, background_color)
                processed_images.append(pil2tensor(composed))

            out_image = torch.cat(processed_images, dim=0)
            out_mask = torch.cat(processed_masks, dim=0)
            out_mask_image = out_mask.unsqueeze(-1).expand(-1, -1, -1, 3)

            return (out_image, out_mask, out_mask_image)
        finally:
            if unload_model:
                self._reset_model()
            clean_vram()


NODE_CLASS_MAPPINGS = {
    "AILab_BiRefNetV2": AILab_BiRefNetV2,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AILab_BiRefNetV2": "BiRefNet V2 (RMBG)",
}

import cv2
import numpy as np
from PIL import Image

BACKGROUND, UNKNOWN, FOREGROUND = 0, 128, 255


def normalize_trimap(trimap) -> np.ndarray:
    t = np.asarray(trimap.convert("L") if isinstance(trimap, Image.Image) else trimap)
    if t.ndim == 3:
        t = t[..., 0]
    if t.dtype != np.uint8:
        scale = 255.0 if t.max() <= 1.0 else 1.0
        t = np.clip(np.round(t.astype(np.float32) * scale), 0, 255).astype(np.uint8)
    out = np.full(t.shape, UNKNOWN, np.uint8)
    out[t <= 10] = BACKGROUND
    out[t >= 245] = FOREGROUND
    return out


def mask_to_trimap(mask_np: np.ndarray, erode_pixels: int = 10, dilate_pixels: int = 20) -> np.ndarray:
    m = np.asarray(mask_np, dtype=np.float32)
    if m.ndim == 3:
        m = m[..., 0]
    if m.max() > 1.0:
        m = m / 255.0
    binary = (m >= 0.5).astype(np.uint8) * 255

    if erode_pixels > 0:
        k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_pixels * 2 + 1, erode_pixels * 2 + 1))
        fg = cv2.erode(binary, k_e)
    else:
        fg = binary

    if dilate_pixels > 0:
        k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_pixels * 2 + 1, dilate_pixels * 2 + 1))
        bg_inv = cv2.dilate(binary, k_d)
    else:
        bg_inv = binary

    trimap = np.full(binary.shape, UNKNOWN, dtype=np.uint8)
    trimap[bg_inv == 0] = BACKGROUND
    trimap[fg == 255] = FOREGROUND
    return trimap


def mask_to_transparent_trimap(mask_np: np.ndarray, dilate_pixels: int = 20) -> np.ndarray:
    m = np.asarray(mask_np, dtype=np.float32)
    if m.ndim == 3:
        m = m[..., 0]
    if m.max() > 1.0:
        m = m / 255.0
    binary = (m >= 0.5).astype(np.uint8) * 255

    if dilate_pixels > 0:
        k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_pixels * 2 + 1, dilate_pixels * 2 + 1))
        region = cv2.dilate(binary, k_d)
    else:
        region = binary

    trimap = np.full(binary.shape, BACKGROUND, dtype=np.uint8)
    trimap[region > 0] = UNKNOWN
    return trimap

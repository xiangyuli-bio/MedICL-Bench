"""Deterministic image formatting and mask post-processing for visual ICL models.

All rules are strictly fixed a priori (no GT peeking, no per-sample threshold tuning):
  - Support mask rendering: pure white (255,255,255) foreground on pure black (0,0,0) background.
  - Input resizing: aspect-preserving resize with max side = `max_side` (default 512) for VLMs & image-gen models.
  - Generated mask extraction: convert generated RGB image to grayscale luminance (0..255),
    bilinear resize back to query (H, W), threshold >= 128.
"""

from __future__ import annotations

import io
import numpy as np
from PIL import Image


def resize_max_side(img: Image.Image, max_side: int = 512, is_mask: bool = False) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / float(max(w, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resample = Image.NEAREST if is_mask else Image.BILINEAR
    return img.resize((nw, nh), resample=resample)


def mask_bool_to_bw_pil(mask: np.ndarray, max_side: int = 512) -> Image.Image:
    u8 = (np.asarray(mask, dtype=bool).astype(np.uint8)) * 255
    pil = Image.fromarray(u8, mode="L").convert("RGB")
    return resize_max_side(pil, max_side=max_side, is_mask=True)


def rgb_array_to_pil(rgb: np.ndarray, max_side: int = 512) -> Image.Image:
    pil = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    return resize_max_side(pil, max_side=max_side, is_mask=False)


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def extract_binary_mask_from_generated_image(
    gen_img: Image.Image,
    target_h: int,
    target_w: int,
    threshold: int = 128,
) -> np.ndarray:
    """Deterministically recover a binary [target_h, target_w] mask from a generated BW mask image."""
    gray = gen_img.convert("L")
    if gray.size != (target_w, target_h):
        gray = gray.resize((target_w, target_h), resample=Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    return arr >= threshold

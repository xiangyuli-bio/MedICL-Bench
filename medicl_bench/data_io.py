"""Unified 10-modality clinical image & mask loader with optional local caching."""

from functools import lru_cache
from pathlib import Path
import json
import os
import re
import subprocess
import threading
from typing import Any, Optional

import nibabel as nib
import numpy as np
from PIL import Image

from .config import CACHE_DIR, REMOTE_DATA_ROOT, LOCAL_CANONICAL_DIR, ROOT_DIR


_DL_LOCKS_GUARD = threading.Lock()
_DL_LOCKS: dict[str, threading.Lock] = {}


def resolve_local_file(rel_path: str) -> Path:
    """Resolve a canonical/... path locally, syncing from MEDICL_REMOTE_ROOT into CACHE_DIR if configured."""
    local_candidate = ROOT_DIR / rel_path
    if local_candidate.exists():
        return local_candidate

    cached = CACHE_DIR / rel_path
    if cached.exists() and cached.stat().st_size > 0:
        return cached

    if not REMOTE_DATA_ROOT:
        raise FileNotFoundError(
            f"Dataset file not found at {local_candidate}. "
            "Place canonical datasets under MEDICL_BENCH_ROOT or configure MEDICL_REMOTE_ROOT."
        )

    with _DL_LOCKS_GUARD:
        lock = _DL_LOCKS.setdefault(rel_path, threading.Lock())
    with lock:
        if cached.exists() and cached.stat().st_size > 0:
            return cached
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_name(f"{cached.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        remote = f"{REMOTE_DATA_ROOT}/{rel_path}"
        subprocess.run(["rclone", "copyto", remote, str(tmp)], check=True)
        tmp.replace(cached)
        return cached


def load_manifest_index(dataset: str) -> dict[str, dict[str, Any]]:
    """Load canonical/manifests/<dataset>.jsonl keyed by sample_id and case_id."""
    rel = f"canonical/manifests/{dataset}.jsonl"
    p = resolve_local_file(rel)
    idx: dict[str, dict[str, Any]] = {}
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            idx[rec["sample_id"]] = rec
            idx[rec["case_id"]] = rec
    return idx


def eval_mask_rule(label_arr: np.ndarray, rule: str) -> np.ndarray:
    """Safely evaluate mask_rule strings like 'label == 1', 'label in [1, 2, 3]', 'label > 0'."""
    rule = rule.strip()
    m_eq = re.fullmatch(r"label\s*==\s*(\d+)", rule)
    if m_eq:
        return label_arr == int(m_eq.group(1))
    m_gt = re.fullmatch(r"label\s*>\s*(\d+)", rule)
    if m_gt:
        return label_arr > int(m_gt.group(1))
    m_ge = re.fullmatch(r"label\s*>=\s*(\d+)", rule)
    if m_ge:
        return label_arr >= int(m_ge.group(1))
    m_in = re.fullmatch(r"label\s+in\s+\[([0-9,\s]+)\]", rule)
    if m_in:
        vals = [int(x.strip()) for x in m_in.group(1).split(",") if x.strip()]
        return np.isin(label_arr, vals)
    raise ValueError(f"Unsupported mask_rule: {rule!r}")


def _robust_normalize_to_u8(arr: np.ndarray, modality: str = "") -> np.ndarray:
    """Deterministic intensity windowing / percentile normalization to uint8 [0, 255]."""
    arr = np.asarray(arr, dtype=np.float32)
    mod_l = modality.lower()
    if mod_l == "ct":
        # Standard soft-tissue abdominal/thoracic CT window [-200, 300] HU
        lo, hi = -200.0, 300.0
    else:
        # Robust 0.5–99.5 percentile over non-zero or all pixels
        nz = arr[arr > 0] if np.any(arr > 0) else arr.ravel()
        if nz.size < 16:
            nz = arr.ravel()
        lo = float(np.percentile(nz, 0.5))
        hi = float(np.percentile(nz, 99.5))
        if hi <= lo + 1e-6:
            lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo + 1e-6:
            return np.zeros(arr.shape, dtype=np.uint8)
    clipped = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (clipped * 255.0 + 0.5).astype(np.uint8)


@lru_cache(maxsize=64)
def _load_nifti_zyx(path_str: str) -> np.ndarray:
    """Load NIfTI into ZYX (3D) or CZYX (4D) matching canonical shape_zyx convention."""
    arr = np.asarray(nib.load(path_str).dataobj)
    if arr.ndim == 3:
        return np.transpose(arr, (2, 1, 0))
    if arr.ndim == 4:
        return np.transpose(arr, (3, 2, 1, 0))
    raise ValueError(f"Unexpected NIfTI ndim={arr.ndim} for {path_str}")


def _resolve_slice_idx(entry: dict[str, Any], z_len: int) -> int:
    sidx = entry.get("slice_idx")
    if sidx is not None:
        return max(0, min(z_len - 1, int(sidx)))
    valid = entry.get("valid_slices") or []
    if valid:
        return max(0, min(z_len - 1, int(valid[len(valid) // 2])))
    return z_len // 2


def load_case_2d(
    entry: dict[str, Any],
    modality: str,
    manifest_rec: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[tuple[float, float]]]:
    """Load a 2D (RGB uint8 [H,W,3], binary mask bool [H,W], spacing_yx or None) for any clinical dataset entry."""
    img_path = resolve_local_file(entry["image_path"])
    lbl_path = resolve_local_file(entry["label_path"])
    mask_rule = entry.get("mask_rule", "label == 1")

    spacing_yx: Optional[tuple[float, float]] = None
    if manifest_rec and manifest_rec.get("spacing"):
        sp = manifest_rec["spacing"]
        if len(sp) == 3:
            spacing_yx = (float(sp[1]), float(sp[2]))
        elif len(sp) == 2:
            spacing_yx = (float(sp[0]), float(sp[1]))

    if img_path.name.endswith(".nii.gz") or img_path.name.endswith(".nii"):
        img_vol = _load_nifti_zyx(str(img_path))
        lbl_vol = _load_nifti_zyx(str(lbl_path))

        if img_vol.ndim == 4:
            # 4D CZYX (e.g. msd_brain_tumor, msd_prostate) -> pseudo-RGB per manifest
            z_len = img_vol.shape[1]
            sidx = _resolve_slice_idx(entry, z_len)
            pseudo_indices = None
            if manifest_rec and manifest_rec.get("image_channels"):
                prgb = manifest_rec["image_channels"].get("pseudo_rgb")
                if prgb and prgb.get("indices"):
                    pseudo_indices = prgb["indices"]
            if pseudo_indices is None:
                c = img_vol.shape[0]
                pseudo_indices = [0, min(1, c - 1), min(2, c - 1)]
            chans = [
                _robust_normalize_to_u8(img_vol[ci, sidx], modality=modality)
                for ci in pseudo_indices
            ]
            rgb = np.stack(chans, axis=-1)
        else:
            z_len = img_vol.shape[0]
            sidx = _resolve_slice_idx(entry, z_len)
            slc = img_vol[sidx]
            if modality.lower() == "oct" and slc.max() <= 255.0 and slc.min() >= 0.0 and slc.max() > 1.0:
                gray = np.clip(slc, 0, 255).astype(np.uint8)
            else:
                gray = _robust_normalize_to_u8(slc, modality=modality)
            rgb = np.stack([gray, gray, gray], axis=-1)

        lbl_slc = lbl_vol[sidx]
        mask = eval_mask_rule(lbl_slc, mask_rule)
        return rgb, mask.astype(bool), spacing_yx

    # 2D image (TIFF / PNG / JPG)
    img_pil = Image.open(img_path)
    img_arr = np.asarray(img_pil)
    if img_arr.ndim == 2:
        if img_arr.dtype != np.uint8:
            img_arr = _robust_normalize_to_u8(img_arr, modality=modality)
        rgb = np.stack([img_arr, img_arr, img_arr], axis=-1)
    elif img_arr.ndim == 3 and img_arr.shape[2] >= 3:
        rgb = img_arr[:, :, :3].astype(np.uint8)
    else:
        rgb = np.asarray(img_pil.convert("RGB"), dtype=np.uint8)

    lbl_arr = np.asarray(Image.open(lbl_path))
    if lbl_arr.ndim == 3:
        lbl_arr = lbl_arr[:, :, 0]
    mask = eval_mask_rule(lbl_arr, mask_rule)
    return rgb, mask.astype(bool), spacing_yx

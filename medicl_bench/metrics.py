"""MedIA-grade segmentation metrics: Dice, IoU, ASSD (px & mm), HD95 (px & mm), bootstrap CI, Wilcoxon."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.stats import wilcoxon


def _surface_pixels(mask: np.ndarray) -> np.ndarray:
    mask_u8 = np.asarray(mask, dtype=np.uint8)
    if not mask_u8.any():
        return np.zeros(mask_u8.shape, dtype=bool)
    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    eroded = cv2.erode(mask_u8, kernel, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (mask_u8 ^ eroded).astype(bool)


def compute_binary_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing_yx: Optional[tuple[float, float]] = None,
) -> dict[str, Optional[float]]:
    """Compute Dice (0..100), IoU (0..100), Precision, Recall, ASSD (px & mm), HD95 (px & mm).

    Empty prediction convention (strictly transparent for MedIA):
      - If GT is non-empty and Pred is empty:
          * Dice = 0.0, IoU = 0.0, Precision = 0.0, Recall = 0.0
          * ASSD_px / HD95_px = image diagonal sqrt(H^2 + W^2) (penalty), AND
            also tracked via `pred_empty=True` so tables can report both penalized and valid-only distances.
      - If both GT and Pred are empty: Dice = 100.0, ASSD = 0.0, HD95 = 0.0.
    """
    pred_b = np.asarray(pred, dtype=bool)
    gt_b = np.asarray(gt, dtype=bool)
    assert pred_b.shape == gt_b.shape, f"Shape mismatch: pred={pred_b.shape}, gt={gt_b.shape}"

    h, w = gt_b.shape
    pred_sum = int(pred_b.sum())
    gt_sum = int(gt_b.sum())

    if gt_sum == 0 and pred_sum == 0:
        return {
            "dice": 100.0,
            "iou": 100.0,
            "precision": 100.0,
            "recall": 100.0,
            "assd_px": 0.0,
            "hd95_px": 0.0,
            "assd_mm": 0.0 if spacing_yx else None,
            "hd95_mm": 0.0 if spacing_yx else None,
            "pred_empty": True,
            "gt_empty": True,
        }

    inter = int(np.logical_and(pred_b, gt_b).sum())
    union = int(np.logical_or(pred_b, gt_b).sum())
    dice = 100.0 * (2.0 * inter) / max(1, pred_sum + gt_sum)
    iou = 100.0 * inter / max(1, union)
    precision = 100.0 * inter / pred_sum if pred_sum > 0 else 0.0
    recall = 100.0 * inter / gt_sum if gt_sum > 0 else 0.0

    diag_px = float(np.hypot(h, w))
    diag_mm = float(np.hypot(h * spacing_yx[0], w * spacing_yx[1])) if spacing_yx else None

    if pred_sum == 0 or gt_sum == 0:
        return {
            "dice": float(dice),
            "iou": float(iou),
            "precision": float(precision),
            "recall": float(recall),
            "assd_px": diag_px,
            "hd95_px": diag_px,
            "assd_mm": diag_mm,
            "hd95_mm": diag_mm,
            "pred_empty": pred_sum == 0,
            "gt_empty": gt_sum == 0,
        }

    s_pred = _surface_pixels(pred_b)
    s_gt = _surface_pixels(gt_b)

    # Pixel units (OpenCV C++ SIMD DIST_MASK_PRECISE is ~50x faster on 24MP ISIC images)
    dt_gt_px = cv2.distanceTransform((~s_gt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    dt_pred_px = cv2.distanceTransform((~s_pred).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d_pred_to_gt_px = dt_gt_px[s_pred]
    d_gt_to_pred_px = dt_pred_px[s_gt]
    all_d_px = np.concatenate([d_pred_to_gt_px, d_gt_to_pred_px])
    assd_px = float(all_d_px.mean())
    hd95_px = float(np.percentile(all_d_px, 95))

    assd_mm = None
    hd95_mm = None
    if spacing_yx is not None:
        dt_gt_mm = distance_transform_edt(~s_gt, sampling=spacing_yx)
        dt_pred_mm = distance_transform_edt(~s_pred, sampling=spacing_yx)
        all_d_mm = np.concatenate([dt_gt_mm[s_pred], dt_pred_mm[s_gt]])
        assd_mm = float(all_d_mm.mean())
        hd95_mm = float(np.percentile(all_d_mm, 95))

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "assd_px": assd_px,
        "hd95_px": hd95_px,
        "assd_mm": assd_mm,
        "hd95_mm": hd95_mm,
        "pred_empty": False,
        "gt_empty": False,
    }


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean, ci_low_95, ci_high_95) using percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    if arr.size == 1:
        v = float(arr[0])
        return (v, v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return (
        float(arr.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def paired_wilcoxon_p(a: list[float], b: list[float]) -> Optional[float]:
    """Two-sided paired Wilcoxon signed-rank p-value (returns None if identical or too small)."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    diff = x - y
    if diff.size < 3 or np.allclose(diff, 0.0):
        return None
    try:
        res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        return float(res.pvalue)
    except ValueError:
        return None

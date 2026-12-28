"""Standardized Multi-Polygon + Hole JSON Contour Codec & Deterministic Rasterizer.

Coordinate convention:
- Normalized integer grid [0, 1000] x [0, 1000] where x in [0, 1000] (left->right), y in [0, 1000] (top->bottom).
- Supports multiple disconnected regions AND interior holes per region:
  {
    "regions": [
      {
        "exterior": [[x1, y1], [x2, y2], ...],
        "holes": [[[hx1, hy1], ...], ...]
      }
    ]
  }
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

import cv2
import numpy as np

COORD_SCALE = 1000


def _norm_to_px(pts: list[list[float]], h: int, w: int) -> Optional[np.ndarray]:
    if not isinstance(pts, list) or len(pts) < 3:
        return None
    out = []
    for pt in pts:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        try:
            x = float(pt[0])
            y = float(pt[1])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        # Clamp to [0, 1000]
        x = max(0.0, min(float(COORD_SCALE), x))
        y = max(0.0, min(float(COORD_SCALE), y))
        px = int(round(x / COORD_SCALE * (w - 1)))
        py = int(round(y / COORD_SCALE * (h - 1)))
        out.append([px, py])
    if len(out) < 3:
        return None
    return np.array(out, dtype=np.int32)


def _px_to_norm(contour: np.ndarray, h: int, w: int) -> list[list[int]]:
    pts = contour.reshape(-1, 2).astype(np.float64)
    if pts.size == 0:
        return []
    nx = np.clip(np.rint(pts[:, 0] / max(1, w - 1) * COORD_SCALE), 0, COORD_SCALE).astype(np.int32)
    ny = np.clip(np.rint(pts[:, 1] / max(1, h - 1) * COORD_SCALE), 0, COORD_SCALE).astype(np.int32)
    stacked = np.stack([nx, ny], axis=1)
    if len(stacked) > 1:
        keep = np.ones(len(stacked), dtype=bool)
        keep[1:] = np.any(stacked[1:] != stacked[:-1], axis=1)
        stacked = stacked[keep]
    return stacked.tolist()


def encode_mask_to_contours(
    mask: np.ndarray,
    max_regions: Optional[int] = None,
    max_points_per_poly: Optional[int] = None,
    epsilon_frac: float = 0.005,
    min_area_px: int = 1,
) -> dict[str, Any]:
    """Encode a binary mask [H, W] into standardized multi-polygon + hole JSON dict.

    Used for:
      1. GT Format Ceiling Calibration (measuring representation ceiling under realistic VLM output budgets).
      2. Optional text-example inspection.
    """
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    h, w = mask_u8.shape
    contours, hierarchy = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return {"regions": []}

    hier = hierarchy[0]  # shape (N, 4): [next, prev, first_child, parent]

    def simplify(cnt: np.ndarray) -> list[list[int]]:
        peri = cv2.arcLength(cnt, True)
        eps = epsilon_frac * peri
        approx = cv2.approxPolyDP(cnt, eps, True) if eps > 0 else cnt
        # If budget capped, iteratively relax epsilon or subsample vertices
        if max_points_per_poly is not None and len(approx) > max_points_per_poly:
            for mult in [2.0, 4.0, 8.0, 16.0]:
                approx2 = cv2.approxPolyDP(cnt, max(eps, 0.5) * mult, True)
                if len(approx2) <= max_points_per_poly:
                    approx = approx2
                    break
            if len(approx) > max_points_per_poly:
                idx = np.linspace(0, len(approx) - 1, max_points_per_poly, dtype=int)
                approx = approx[idx]
        pts = _px_to_norm(approx, h, w)
        return pts

    regions_with_area = []
    for i, cnt in enumerate(contours):
        if hier[i][3] != -1:
            continue  # child (hole) handled via parent
        area = float(cv2.contourArea(cnt))
        if area < min_area_px and len(cnt) < 3:
            continue
        ext_pts = simplify(cnt)
        if len(ext_pts) < 3:
            # Tiny 1-2px nucleus: build 4-point bounding box so it is representable
            x, y, bw, bh = cv2.boundingRect(cnt)
            box = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], dtype=np.int32)
            ext_pts = _px_to_norm(box, h, w)
            if len(ext_pts) < 3:
                continue

        holes = []
        child = hier[i][2]
        while child != -1:
            h_cnt = contours[child]
            if cv2.contourArea(h_cnt) >= max(4.0, float(min_area_px)):
                h_pts = simplify(h_cnt)
                if len(h_pts) >= 3:
                    holes.append(h_pts)
            child = hier[child][0]

        regions_with_area.append((area, {"exterior": ext_pts, "holes": holes}))

    # Sort largest area first so max_regions keeps dominant structures deterministically
    regions_with_area.sort(key=lambda x: x[0], reverse=True)
    if max_regions is not None:
        regions_with_area = regions_with_area[:max_regions]

    return {"regions": [r for _, r in regions_with_area]}


def rasterize_contours(data: dict[str, Any], h: int, w: int) -> tuple[np.ndarray, dict[str, int]]:
    """Deterministically rasterize multi-polygon + hole JSON dict into binary mask [H, W]."""
    mask = np.zeros((h, w), dtype=np.uint8)
    stats = {"num_regions": 0, "num_holes": 0, "num_vertices": 0}
    if not isinstance(data, dict):
        return mask.astype(bool), stats

    regions = data.get("regions")
    if regions is None and "polygons" in data:
        # Graceful compatibility if model emits {"polygons": [[[x,y],...]]}
        regions = [{"exterior": p, "holes": []} for p in data["polygons"] if isinstance(p, list)]
    if not isinstance(regions, list):
        return mask.astype(bool), stats

    for reg in regions:
        if isinstance(reg, list):
            ext_raw, holes_raw = reg, []
        elif isinstance(reg, dict):
            ext_raw = reg.get("exterior") or reg.get("polygon") or reg.get("points") or []
            holes_raw = reg.get("holes") or []
        else:
            continue

        ext_arr = _norm_to_px(ext_raw, h, w)
        if ext_arr is None:
            continue
        reg_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(reg_mask, [ext_arr], 1)
        stats["num_regions"] += 1
        stats["num_vertices"] += len(ext_arr)

        if isinstance(holes_raw, list):
            for h_poly in holes_raw:
                h_arr = _norm_to_px(h_poly, h, w)
                if h_arr is not None:
                    cv2.fillPoly(reg_mask, [h_arr], 0)
                    stats["num_holes"] += 1
                    stats["num_vertices"] += len(h_arr)

        mask = np.maximum(mask, reg_mask)

    return mask.astype(bool), stats


def _extract_json_block(text: str) -> Optional[str]:
    if not text or not text.strip():
        return None
    # Prefer fenced ```json ... ``` blocks
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    # Otherwise find outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return None


def parse_vlm_contour_response(
    raw_text: str,
    h: int,
    w: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Parse raw VLM text response into binary mask + diagnostic status.

    Status values:
      - 'ok': valid JSON parsed and non-empty foreground mask rasterized
      - 'empty_mask': valid JSON parsed, explicitly returned empty regions (0 foreground pixels)
      - 'empty_output': empty / whitespace model output
      - 'format_error': invalid or unparseable JSON / missing valid polygons
    """
    if not raw_text or not raw_text.strip():
        return np.zeros((h, w), dtype=bool), {"status": "empty_output", "num_regions": 0, "num_vertices": 0}

    block = _extract_json_block(raw_text)
    if block is None:
        return np.zeros((h, w), dtype=bool), {"status": "format_error", "error": "no_json_object", "num_regions": 0, "num_vertices": 0}

    try:
        parsed = json.loads(block)
    except json.JSONDecodeError as e:
        # Attempt minor cleanup of trailing commas
        cleaned = re.sub(r",\s*([}\]])", r"\1", block)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            return np.zeros((h, w), dtype=bool), {"status": "format_error", "error": f"json_decode:{e}", "num_regions": 0, "num_vertices": 0}

    if not isinstance(parsed, dict) or ("regions" not in parsed and "polygons" not in parsed):
        return np.zeros((h, w), dtype=bool), {"status": "format_error", "error": "missing_regions_key", "num_regions": 0, "num_vertices": 0}

    mask, stats = rasterize_contours(parsed, h, w)
    if int(mask.sum()) == 0:
        return mask, {"status": "empty_mask", **stats}
    return mask, {"status": "ok", **stats}


def estimate_json_tokens(contour_dict: dict[str, Any]) -> int:
    """Approximate token count of compact JSON contour representation (~3.5 chars/token for numbers/brackets)."""
    s = json.dumps(contour_dict, separators=(",", ":"))
    return max(1, int(round(len(s) / 3.5)))

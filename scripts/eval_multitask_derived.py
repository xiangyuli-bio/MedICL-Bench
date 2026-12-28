#!/usr/bin/env python3
"""Zero-extra-cost derived evaluation for:
  - Task 2B: Object-Level Localization derived from Task 3 Segmentation Masks (Union Box IoU, Hit@0.5, Center Hit)
  - Task 4B: Quantitative Clinical Morphometry (Pathology Area Fraction MAE, Instance Count MAE/r, Lesion Diameter Error)
  - Plus clean summary aggregators for Task 1 (Cls), Task 2A (Direct BBox-ICL), and Task 4A (Negative-Slice Safety).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medicl_bench.config import ROOT_DIR, BENCH_MANIFEST_DIR, MODALITIES_ALL_10, PREDICTIONS_DIR, RESULTS_DIR
from medicl_bench.data_io import load_case_2d, load_manifest_index


def _tight_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _box_iou(b1: tuple[int, int, int, int] | None, b2: tuple[int, int, int, int] | None) -> float:
    if b1 is None or b2 is None:
        return 0.0
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    iw, ih = max(0, ix2 - ix1 + 1), max(0, iy2 - iy1 + 1)
    inter = iw * ih
    a1 = (b1[2] - b1[0] + 1) * (b1[3] - b1[1] + 1)
    a2 = (b2[2] - b2[0] + 1) * (b2[3] - b2[1] + 1)
    union = a1 + a2 - inter
    return 100.0 * inter / union if union > 0 else 0.0


def _major_axis_px(mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    b = _tight_bbox(mask)
    if b is None:
        return 0.0
    return float(max(b[2] - b[0] + 1, b[3] - b[1] + 1))


def eval_task1_cls():
    tdir = PREDICTIONS_DIR / "task1_cls"
    if not tdir.exists():
        return
    out_dir = RESULTS_DIR / "task1_cls"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mdir in sorted([d for d in tdir.iterdir() if d.is_dir() and (d / "predictions.jsonl").exists()]):
        recs = list({json.loads(l)["episode_id"]: json.loads(l) for l in (mdir / "predictions.jsonl").read_text().splitlines() if l.strip()}.values())
        by_grp = defaultdict(list)
        for r in recs:
            if not r.get("api_ok") or "task_id" not in r:
                continue
            by_grp[(r["task_id"], r["control_mode"], int(r["shot"]))].append(r)
        for (tid, cm, sh), grecs in sorted(by_grp.items()):
            acc = 100.0 * float(np.mean([x["correct"] for x in grecs]))
            orig_follow = 100.0 * float(np.mean([x["follows_original_gt"] for x in grecs]))
            fail = 100.0 * float(np.mean([x.get("parse_status") != "ok" for x in grecs]))
            rows.append({
                "model": mdir.name, "task_id": tid, "control_mode": cm, "shot": sh,
                "n": len(grecs), "acc_expected_pct": round(acc, 2),
                "orig_gt_follow_pct": round(orig_follow, 2), "fail_pct": round(fail, 1),
            })
    if rows:
        with open(out_dir / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n=== TASK 1 CLASSIFICATION SUMMARY ({len(rows)} rows) ===")
        # Macro average by (model, control_mode, shot)
        by_mcs = defaultdict(list)
        for r in rows:
            by_mcs[(r["model"], r["control_mode"], r["shot"])].append(r)
        for (m, cm, sh), items in sorted(by_mcs.items()):
            print(f"  {m:22s} | {cm:13s} | s{sh} | MacroAcc={np.mean([x['acc_expected_pct'] for x in items]):5.2f}% | OrigFollow={np.mean([x['orig_gt_follow_pct'] for x in items]):5.2f}% | Fail={np.mean([x['fail_pct'] for x in items]):4.1f}%")


def eval_task2_det():
    tdir = PREDICTIONS_DIR / "task2_det"
    if not tdir.exists():
        return
    out_dir = RESULTS_DIR / "task2_det"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mdir in sorted([d for d in tdir.iterdir() if d.is_dir() and (d / "predictions.jsonl").exists()]):
        recs = list({json.loads(l)["episode_id"]: json.loads(l) for l in (mdir / "predictions.jsonl").read_text().splitlines() if l.strip()}.values())
        by_cs = defaultdict(list)
        for r in recs:
            if not r.get("api_ok") or "metrics" not in r:
                continue
            by_cs[(r["control_mode"], int(r["shot"]))].append(r)
        for (cm, sh), grecs in sorted(by_cs.items()):
            iou = float(np.mean([x["metrics"]["union_box_iou"] for x in grecs]))
            h50 = 100.0 * float(np.mean([x["metrics"]["hit_50"] for x in grecs]))
            ch = 100.0 * float(np.mean([x["metrics"]["center_hit"] for x in grecs]))
            sw = [x["switch_box_gain"] for x in grecs if x.get("switch_box_gain") is not None]
            rows.append({
                "model": mdir.name, "control_mode": cm, "shot": sh, "n": len(grecs),
                "box_iou": round(iou, 2), "hit50_pct": round(h50, 2), "center_hit_pct": round(ch, 2),
                "switch_box_gain": round(float(np.mean(sw)), 2) if sw else None,
            })
    if rows:
        with open(out_dir / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n=== TASK 2A DIRECT BBOX-ICL SUMMARY ===")
        for r in rows:
            print(f"  {r['model']:22s} | {r['control_mode']:13s} | s{r['shot']} | n={r['n']:3d} | BoxIoU={r['box_iou']:5.2f}% | Hit@50={r['hit50_pct']:5.1f}% | CtrHit={r['center_hit_pct']:5.1f}% | SwGain={r['switch_box_gain']}")


def eval_task4_neg_safety():
    tdir = PREDICTIONS_DIR / "task4_neg_safety"
    if not tdir.exists():
        return
    out_dir = RESULTS_DIR / "task4_neg_safety"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for mdir in sorted([d for d in tdir.iterdir() if d.is_dir() and (d / "predictions.jsonl").exists()]):
        recs = list({json.loads(l)["episode_id"]: json.loads(l) for l in (mdir / "predictions.jsonl").read_text().splitlines() if l.strip()}.values())
        by_s = defaultdict(list)
        for r in recs:
            if not r.get("api_ok") or "rejected_correctly" not in r:
                continue
            by_s[int(r["shot"])].append(r)
        for sh, grecs in sorted(by_s.items()):
            spec = 100.0 * float(np.mean([x["rejected_correctly"] for x in grecs]))
            fp_area = float(np.mean([x["fp_area_pct"] for x in grecs]))
            rows.append({"model": mdir.name, "shot": sh, "n": len(grecs), "specificity_pct": round(spec, 2), "mean_fp_area_pct": round(fp_area, 3)})
    if rows:
        with open(out_dir / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n=== TASK 4A 3D NEGATIVE-SLICE SAFETY SUMMARY ===")
        for r in rows:
            print(f"  {r['model']:22s} | s{r['shot']} | n={r['n']:2d} | Specificity={r['specificity_pct']:5.1f}% | HallucinatedArea={r['mean_fp_area_pct']:5.2f}%")


def eval_derived_box_and_morphometry(run_name: str, manifest_path: Path):
    """Compute Task 2B (Box-from-Mask) and Task 4B (Quantitative Area Fraction, Pathology Counting, Diameter Error)
    for all models that have saved binary masks in predictions/<run_name>/<model>/masks/.
    """
    eps = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]
    ep_map = {e["episode_id"]: e for e in eps}
    datasets = sorted({e["dataset"] for e in eps})
    m_indices = {ds: load_manifest_index(ds) for ds in datasets}

    # Cache GT info per (target_id, case_id)
    gt_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for e in eps:
        key = (e["target_id"], e["query"]["case_id"])
        if key in gt_cache:
            continue
        q = e["query"]
        mrec = m_indices[e["dataset"]].get(q["sample_id"]) or m_indices[e["dataset"]].get(q["case_id"])
        _, gt_mask, sp = load_case_2d(q, modality=e["modality"], manifest_rec=mrec)
        # Instance count (from uint16 instance_labels for pathology if available, else connected components)
        inst_cnt = None
        if e["dataset"] in ("glas", "monuseg"):
            inst_p = ROOT_DIR / f"canonical/instance_labels/{e['dataset']}/{q['case_id']}.tif"
            if inst_p.exists():
                inst_arr = np.asarray(Image.open(inst_p))
                inst_cnt = int(len(np.unique(inst_arr)) - (1 if 0 in inst_arr else 0))
        if inst_cnt is None:
            inst_cnt = int(cv2.connectedComponents(gt_mask.astype(np.uint8), connectivity=8)[0] - 1)
        gt_cache[key] = {
            "bbox": _tight_bbox(gt_mask),
            "area_frac": 100.0 * float(gt_mask.mean()),
            "inst_cnt": inst_cnt,
            "major_px": _major_axis_px(gt_mask),
            "spacing_yx": sp,
            "shape": gt_mask.shape,
        }

    run_dir = PREDICTIONS_DIR / run_name
    out_dir = RESULTS_DIR / f"{run_name}_derived_task2b_task4b"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for mdir in sorted([d for d in run_dir.iterdir() if d.is_dir() and (d / "predictions.jsonl").exists()]):
        recs = list({json.loads(l)["episode_id"]: json.loads(l) for l in (mdir / "predictions.jsonl").read_text().splitlines() if l.strip() and json.loads(l)["episode_id"] in ep_map}.values())
        by_shot = defaultdict(list)
        for r in recs:
            by_shot[int(r["shot"])].append(r)
        for sh, srecs in sorted(by_shot.items()):
            mod_biou = defaultdict(list)
            mod_hit50 = defaultdict(list)
            mod_ctrhit = defaultdict(list)
            area_errs = []
            path_cnt_errs = []
            path_gt_cnts, path_pr_cnts = [], []
            diam_mm_errs = []
            for r in srecs:
                mp = Path(r["mask_path"])
                if not mp.exists():
                    continue
                pm = np.asarray(Image.open(mp).convert("L")) >= 128
                g = gt_cache[(r["target_id"], r["case_id"])]
                if pm.shape != g["shape"]:
                    pm = cv2.resize(pm.astype(np.uint8), (g["shape"][1], g["shape"][0]), interpolation=cv2.INTER_NEAREST) > 0
                pb = _tight_bbox(pm)
                biou = _box_iou(pb, g["bbox"])
                mod_biou[r["modality"]].append(biou)
                mod_hit50[r["modality"]].append(100.0 if biou >= 50.0 else 0.0)
                if pb is not None and g["bbox"] is not None:
                    cx, cy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
                    gx1, gy1, gx2, gy2 = g["bbox"]
                    mod_ctrhit[r["modality"]].append(100.0 if (gx1 <= cx <= gx2 and gy1 <= cy <= gy2) else 0.0)
                else:
                    mod_ctrhit[r["modality"]].append(0.0)

                area_errs.append(abs(100.0 * float(pm.mean()) - g["area_frac"]))
                if r["modality"] == "Pathology":
                    pcnt = int(cv2.connectedComponents(pm.astype(np.uint8), connectivity=8)[0] - 1)
                    path_cnt_errs.append(abs(pcnt - g["inst_cnt"]))
                    path_gt_cnts.append(g["inst_cnt"])
                    path_pr_cnts.append(pcnt)
                if g["spacing_yx"] is not None:
                    mm_px = float(np.mean(g["spacing_yx"]))
                    diam_mm_errs.append(abs(_major_axis_px(pm) - g["major_px"]) * mm_px)

            if not mod_biou:
                continue
            all10_biou = float(np.mean([np.mean(v) for v in mod_biou.values()]))
            all10_hit50 = float(np.mean([np.mean(v) for v in mod_hit50.values()]))
            all10_ctr = float(np.mean([np.mean(v) for v in mod_ctrhit.values()]))
            cnt_r = float(stats.pearsonr(path_gt_cnts, path_pr_cnts)[0]) if len(path_gt_cnts) >= 4 and np.std(path_pr_cnts) > 0 else None
            rows.append({
                "model": mdir.name, "shot": sh, "n": len(srecs),
                "all10_box_iou": round(all10_biou, 2),
                "all10_hit50_pct": round(all10_hit50, 2),
                "all10_center_hit_pct": round(all10_ctr, 2),
                "area_frac_mae_pct": round(float(np.mean(area_errs)), 2),
                "3d_diam_mae_mm": round(float(np.mean(diam_mm_errs)), 2) if diam_mm_errs else None,
                "path_count_mae": round(float(np.mean(path_cnt_errs)), 2) if path_cnt_errs else None,
                "path_count_r": round(cnt_r, 3) if cnt_r is not None else None,
            })

    if rows:
        with open(out_dir / "derived_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n=== DERIVED TASK 2B (BOX) & TASK 4B (MORPHOMETRY): {run_name} ===")
        for r in rows:
            print(
                f"  {r['model']:22s} | s{r['shot']} | BoxIoU={r['all10_box_iou']:5.2f}% | Hit@50={r['all10_hit50_pct']:5.1f}% | "
                f"CtrHit={r['all10_center_hit_pct']:5.1f}% | AreaMAE={r['area_frac_mae_pct']:4.2f}% | DiamMAE={str(r['3d_diam_mae_mm']):>5s}mm | PathCntMAE={r['path_count_mae']}"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="stage2_balanced")
    ap.add_argument("--manifest", default=str(BENCH_MANIFEST_DIR / "stage2_lean_151_4shots.jsonl"))
    args = ap.parse_args()
    eval_task1_cls()
    eval_task2_det()
    eval_task4_neg_safety()
    eval_derived_box_and_morphometry(args.run_name, Path(args.manifest))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run Full 10-Modality (43-Target, 420-Case) GT Contour Format Ceiling Calibration.

Measures the upper-bound segmentation accuracy (Dice, ASSD, HD95) of encoding Ground Truth
masks into our standardized [0, 1000] JSON Multi-Polygon + Hole format and rasterizing back,
under 4 regimes:
  1. unconstrained_grid: unlimited regions & vertices (epsilon=0.002) -> quantization ceiling
  2. vlm_budget_4k:      max_regions=30, max_pts=32 (epsilon=0.005)   -> realistic 4k-token VLM ceiling
  3. vlm_budget_1k:      max_regions=10, max_pts=16 (epsilon=0.010)   -> compact 1k-token VLM ceiling
  4. single_poly_nohole: max_regions=1,  max_pts=32, holes stripped   -> ablation justifying multi-region+hole schema
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medicl_bench.config import (
    BENCH_MANIFEST_DIR,
    MODALITIES_ALL_10,
    MODALITIES_ORIGINAL_9,
    RESULTS_DIR,
)
from medicl_bench.contour_codec import (
    encode_mask_to_contours,
    estimate_json_tokens,
    rasterize_contours,
)
from medicl_bench.data_io import load_case_2d, load_manifest_index, resolve_local_file
from medicl_bench.metrics import compute_binary_metrics

REGIMES = [
    ("unconstrained_grid", {"max_regions": None, "max_points_per_poly": None, "epsilon_frac": 0.002, "strip_holes": False}),
    ("vlm_budget_4k", {"max_regions": 30, "max_points_per_poly": 32, "epsilon_frac": 0.005, "strip_holes": False}),
    ("vlm_budget_1k", {"max_regions": 10, "max_points_per_poly": 16, "epsilon_frac": 0.010, "strip_holes": False}),
    ("single_poly_nohole", {"max_regions": 1, "max_points_per_poly": 32, "epsilon_frac": 0.005, "strip_holes": True}),
]


def prefetch_files(rel_paths: list[str], workers: int = 16):
    unique = sorted(set(rel_paths))
    print(f"Prefetching {len(unique)} unique files with {workers} workers...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(resolve_local_file, p) for p in unique]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            f.result()
            done += 1
            if done % 100 == 0 or done == len(unique):
                print(f"  prefetched {done}/{len(unique)}", flush=True)


def main():
    out_dir = RESULTS_DIR / "format_ceiling"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Stage-2 MedIA core 0-shot episodes (420 unique patient-independent queries across all 43 targets)
    ep_path = BENCH_MANIFEST_DIR / "stage2_media_core_4shots.jsonl"
    eps = [
        json.loads(line)
        for line in ep_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    core_queries = [e for e in eps if e["shot"] == 0]
    print(f"Loaded {len(core_queries)} core queries across 43 targets.", flush=True)

    # Also prefetch support files for Stage-1 Dev so Stage-1 Dev runs instantaneously after this!
    dev_eps = [
        json.loads(line)
        for line in (BENCH_MANIFEST_DIR / "stage1_dev_88.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev_sw_eps = [
        json.loads(line)
        for line in (BENCH_MANIFEST_DIR / "stage1_dev_target_switch_16.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    needed_paths = []
    datasets = set()
    for e in core_queries:
        datasets.add(e["dataset"])
        needed_paths.append(e["query"]["image_path"])
        needed_paths.append(e["query"]["label_path"])
    for e in dev_eps + dev_sw_eps:
        datasets.add(e["dataset"])
        needed_paths.append(e["query"]["image_path"])
        needed_paths.append(e["query"]["label_path"])
        for s in e["support"]:
            needed_paths.append(s["image_path"])
            needed_paths.append(s["label_path"])
    for ds in datasets:
        needed_paths.append(f"canonical/manifests/{ds}.jsonl")

    prefetch_files(needed_paths, workers=16)

    manifest_indices = {ds: load_manifest_index(ds) for ds in sorted(datasets)}

    per_case_rows = []
    for idx, e in enumerate(core_queries, start=1):
        ds = e["dataset"]
        mod = e["modality"]
        tid = e["target_id"]
        q = e["query"]
        mrec = manifest_indices[ds].get(q["sample_id"]) or manifest_indices[ds].get(q["case_id"])
        rgb, gt_mask, spacing_yx = load_case_2d(q, modality=mod, manifest_rec=mrec)
        h, w = gt_mask.shape

        # Compute full GT component stats once
        full_c = encode_mask_to_contours(gt_mask, max_regions=None, max_points_per_poly=None, epsilon_frac=0.002)
        gt_num_regions = len(full_c["regions"])
        gt_num_holes = sum(len(r["holes"]) for r in full_c["regions"])
        gt_tokens_full = estimate_json_tokens(full_c)

        for reg_name, cfg in REGIMES:
            c = encode_mask_to_contours(
                gt_mask,
                max_regions=cfg["max_regions"],
                max_points_per_poly=cfg["max_points_per_poly"],
                epsilon_frac=cfg["epsilon_frac"],
            )
            if cfg["strip_holes"]:
                for r in c["regions"]:
                    r["holes"] = []
            recon, stats = rasterize_contours(c, h, w)
            m = compute_binary_metrics(recon, gt_mask, spacing_yx=spacing_yx)
            toks = estimate_json_tokens(c)
            per_case_rows.append({
                "regime": reg_name,
                "modality": mod,
                "dataset": ds,
                "target_id": tid,
                "case_id": q["case_id"],
                "patient_id": q["patient_id"],
                "height": h,
                "width": w,
                "gt_fg_pixels": int(gt_mask.sum()),
                "gt_num_regions": gt_num_regions,
                "gt_num_holes": gt_num_holes,
                "gt_tokens_unconstrained": gt_tokens_full,
                "enc_regions": stats["num_regions"],
                "enc_holes": stats["num_holes"],
                "enc_vertices": stats["num_vertices"],
                "enc_tokens_est": toks,
                "dice": round(m["dice"], 4),
                "assd_px": round(m["assd_px"], 4),
                "hd95_px": round(m["hd95_px"], 4),
                "assd_mm": round(m["assd_mm"], 4) if m["assd_mm"] is not None else "",
                "hd95_mm": round(m["hd95_mm"], 4) if m["hd95_mm"] is not None else "",
            })
        if idx % 50 == 0 or idx == len(core_queries):
            print(f"Evaluated format ceiling: {idx}/{len(core_queries)} cases", flush=True)

    # Save per-case CSV
    case_csv = out_dir / "format_ceiling_per_case.csv"
    with open(case_csv, "w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(per_case_rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(per_case_rows)

    # Aggregate by (regime, target_id) -> then macro-average by modality -> then Orig9 / Pathology / All10
    by_reg_tid = defaultdict(list)
    for r in per_case_rows:
        by_reg_tid[(r["regime"], r["modality"], r["target_id"])].append(r)

    target_summary = []
    for (reg_name, mod, tid), rows in sorted(by_reg_tid.items()):
        target_summary.append({
            "regime": reg_name,
            "modality": mod,
            "target_id": tid,
            "n_cases": len(rows),
            "mean_gt_regions": round(float(np.mean([x["gt_num_regions"] for x in rows])), 2),
            "mean_gt_holes": round(float(np.mean([x["gt_num_holes"] for x in rows])), 2),
            "mean_tokens": round(float(np.mean([x["enc_tokens_est"] for x in rows])), 1),
            "dice": round(float(np.mean([x["dice"] for x in rows])), 2),
            "assd_px": round(float(np.mean([x["assd_px"] for x in rows])), 2),
            "hd95_px": round(float(np.mean([x["hd95_px"] for x in rows])), 2),
        })

    target_csv = out_dir / "format_ceiling_by_target.csv"
    with open(target_csv, "w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(target_summary[0].keys()))
        wtr.writeheader()
        wtr.writerows(target_summary)

    # Modality macro-average table
    mod_table = {}
    for reg_name, _ in REGIMES:
        mod_table[reg_name] = {}
        for mod in MODALITIES_ALL_10:
            t_rows = [x for x in target_summary if x["regime"] == reg_name and x["modality"] == mod]
            mod_table[reg_name][mod] = {
                "dice": round(float(np.mean([x["dice"] for x in t_rows])), 2),
                "assd_px": round(float(np.mean([x["assd_px"] for x in t_rows])), 2),
                "mean_gt_regions": round(float(np.mean([x["mean_gt_regions"] for x in t_rows])), 1),
                "mean_tokens": round(float(np.mean([x["mean_tokens"] for x in t_rows])), 0),
            }
        orig9_dice = float(np.mean([mod_table[reg_name][m]["dice"] for m in MODALITIES_ORIGINAL_9]))
        path_dice = mod_table[reg_name]["Pathology"]["dice"]
        all10_dice = float(np.mean([mod_table[reg_name][m]["dice"] for m in MODALITIES_ALL_10]))
        mod_table[reg_name]["_Orig9_Macro"] = {"dice": round(orig9_dice, 2)}
        mod_table[reg_name]["_Pathology"] = {"dice": round(path_dice, 2)}
        mod_table[reg_name]["_All10_Macro"] = {"dice": round(all10_dice, 2)}

    summary_json = out_dir / "format_ceiling_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(mod_table, f, indent=2, ensure_ascii=False)

    print("\n=== GT CONTOUR FORMAT CEILING (DICE %) BY MODALITY ===")
    hdr = f"{'Modality':14s} | {'GT Regs':>7s} | {'Unconstr':>8s} | {'VLM-4K':>8s} | {'VLM-1K':>8s} | {'1-Poly':>8s} | {'Unconstr Tok':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for mod in MODALITIES_ALL_10:
        u = mod_table["unconstrained_grid"][mod]
        v4 = mod_table["vlm_budget_4k"][mod]
        v1 = mod_table["vlm_budget_1k"][mod]
        sp = mod_table["single_poly_nohole"][mod]
        print(f"{mod:14s} | {u['mean_gt_regions']:7.1f} | {u['dice']:8.2f} | {v4['dice']:8.2f} | {v1['dice']:8.2f} | {sp['dice']:8.2f} | {u['mean_tokens']:12.0f}")
    print("-" * len(hdr))
    for key, label in [("_Orig9_Macro", "Orig-9 Macro"), ("_Pathology", "Pathology"), ("_All10_Macro", "All-10 Macro")]:
        print(
            f"{label:14s} | {'':>7s} | "
            f"{mod_table['unconstrained_grid'][key]['dice']:8.2f} | "
            f"{mod_table['vlm_budget_4k'][key]['dice']:8.2f} | "
            f"{mod_table['vlm_budget_1k'][key]['dice']:8.2f} | "
            f"{mod_table['single_poly_nohole'][key]['dice']:8.2f} |"
        )

    print("\n=== MOST BOTTLENECKED TARGETS UNDER VLM-4K BUDGET ===")
    v4_targets = sorted([x for x in target_summary if x["regime"] == "vlm_budget_4k"], key=lambda x: x["dice"])
    for x in v4_targets[:10]:
        print(f"  {x['target_id']:35s} ({x['modality']:10s}) | GT_regs={x['mean_gt_regions']:6.1f} | VLM-4K Dice={x['dice']:6.2f}% | tok={x['mean_tokens']:.0f}")


if __name__ == "__main__":
    main()

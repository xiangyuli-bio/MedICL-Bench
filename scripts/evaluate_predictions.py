#!/usr/bin/env python3
"""Aggregate predictions across all models in a run directory into MedIA-grade tables & summary JSON."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medicl_bench.config import MODALITIES_ALL_10, MODALITIES_ORIGINAL_9, PREDICTIONS_DIR, RESULTS_DIR


def load_latest_records(jsonl_path: Path) -> list[dict]:
    by_id = {}
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        # Prefer api_ok=True over failed retry
        prev = by_id.get(rec["episode_id"])
        if prev is None or (rec.get("api_ok") and not prev.get("api_ok")) or rec.get("api_ok"):
            by_id[rec["episode_id"]] = rec
    return list(by_id.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    args = ap.parse_args()

    run_dir = PREDICTIONS_DIR / args.run_name
    out_dir = RESULTS_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = sorted([d for d in run_dir.iterdir() if d.is_dir() and (d / "predictions.jsonl").exists()])
    if not model_dirs:
        print(f"No prediction files found in {run_dir}")
        return

    all_summary = {}
    summary_rows = []

    for mdir in model_dirs:
        model = mdir.name
        recs = load_latest_records(mdir / "predictions.jsonl")
        total_cost = sum(float(r.get("cost_usd", 0.0)) for r in recs)

        # Group by (shot, modality, target_id, patient_id) -> patient-level mean first!
        by_shot = defaultdict(list)
        for r in recs:
            by_shot[int(r["shot"])].append(r)

        model_stats = {"n_records": len(recs), "total_cost_usd": round(total_cost, 4), "shots": {}}

        for shot, s_recs in sorted(by_shot.items()):
            # Patient-level aggregation within each target, then target mean -> modality macro-average
            by_mod_tid_pid = defaultdict(list)
            fail_count = 0
            empty_count = 0
            for r in s_recs:
                st = r.get("parse_status", "unknown")
                if st in ("format_error", "api_error", "empty_output"):
                    fail_count += 1
                if r["metrics"].get("pred_empty"):
                    empty_count += 1
                by_mod_tid_pid[(r["modality"], r["target_id"], r["patient_id"])].append(r)

            by_mod_tid = defaultdict(list)
            for (mod, tid, pid), p_recs in by_mod_tid_pid.items():
                by_mod_tid[(mod, tid)].append({
                    "dice": float(np.mean([x["metrics"]["dice"] for x in p_recs])),
                    "assd_px": float(np.mean([x["metrics"]["assd_px"] for x in p_recs])),
                    "hd95_px": float(np.mean([x["metrics"]["hd95_px"] for x in p_recs])),
                    "switch_net_gain": (
                        float(np.mean([x["switch_net_gain"] for x in p_recs if x.get("switch_net_gain") is not None]))
                        if any(x.get("switch_net_gain") is not None for x in p_recs)
                        else None
                    ),
                })

            by_mod = defaultdict(list)
            for (mod, tid), t_pts in by_mod_tid.items():
                by_mod[mod].append({
                    "target_id": tid,
                    "dice": float(np.mean([x["dice"] for x in t_pts])),
                    "assd_px": float(np.mean([x["assd_px"] for x in t_pts])),
                    "hd95_px": float(np.mean([x["hd95_px"] for x in t_pts])),
                })

            mod_dice = {m: round(float(np.mean([x["dice"] for x in items])), 2) for m, items in by_mod.items()}
            mod_assd = {m: round(float(np.mean([x["assd_px"] for x in items])), 2) for m, items in by_mod.items()}
            orig9_avail = [m for m in MODALITIES_ORIGINAL_9 if m in mod_dice]
            all10_avail = [m for m in MODALITIES_ALL_10 if m in mod_dice]

            orig9_dice = round(float(np.mean([mod_dice[m] for m in orig9_avail])), 2) if orig9_avail else None
            path_dice = mod_dice.get("Pathology")
            all10_dice = round(float(np.mean([mod_dice[m] for m in all10_avail])), 2) if all10_avail else None
            all10_assd = round(float(np.mean([mod_assd[m] for m in all10_avail])), 2) if all10_avail else None

            sw_vals = [r["switch_net_gain"] for r in s_recs if r.get("switch_net_gain") is not None]
            sw_mean = round(float(np.mean(sw_vals)), 2) if sw_vals else None

            model_stats["shots"][str(shot)] = {
                "n": len(s_recs),
                "orig9_macro_dice": orig9_dice,
                "pathology_dice": path_dice,
                "all10_macro_dice": all10_dice,
                "all10_macro_assd_px": all10_assd,
                "fail_rate_pct": round(100.0 * fail_count / max(1, len(s_recs)), 1),
                "empty_mask_rate_pct": round(100.0 * empty_count / max(1, len(s_recs)), 1),
                "switch_net_gain": sw_mean,
                "per_modality_dice": mod_dice,
            }

            summary_rows.append({
                "model": model,
                "shot": shot,
                "n": len(s_recs),
                "orig9_macro_dice": orig9_dice,
                "pathology_dice": path_dice,
                "all10_macro_dice": all10_dice,
                "all10_macro_assd_px": all10_assd,
                "fail_rate_pct": round(100.0 * fail_count / max(1, len(s_recs)), 1),
                "empty_mask_rate_pct": round(100.0 * empty_count / max(1, len(s_recs)), 1),
                "switch_net_gain": sw_mean,
                "cost_usd_model_total": round(total_cost, 4),
            })

        # Compute Delta_ICL(K) = Dice_K - Dice_0
        if "0" in model_stats["shots"] and model_stats["shots"]["0"]["all10_macro_dice"] is not None:
            d0 = model_stats["shots"]["0"]["all10_macro_dice"]
            for k_str, sdata in model_stats["shots"].items():
                if k_str != "0" and sdata["all10_macro_dice"] is not None:
                    sdata["delta_icl_all10"] = round(sdata["all10_macro_dice"] - d0, 2)

        all_summary[model] = model_stats

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2, ensure_ascii=False)

    if summary_rows:
        with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            wtr.writeheader()
            wtr.writerows(summary_rows)

    # Pretty print table
    print(f"\n=== EVALUATION SUMMARY: {args.run_name} ===")
    hdr = f"{'Model':24s} | {'Shot':>4s} | {'Orig9':>6s} | {'Path':>6s} | {'All10':>6s} | {'dICL':>6s} | {'ASSDpx':>7s} | {'Fail%':>5s} | {'Empty%':>6s} | {'SwGain':>6s} | {'Cost$':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for model, mdata in all_summary.items():
        for k_str, sd in mdata["shots"].items():
            o9 = f"{sd['orig9_macro_dice']:6.2f}" if sd["orig9_macro_dice"] is not None else "   N/A"
            pa = f"{sd['pathology_dice']:6.2f}" if sd["pathology_dice"] is not None else "   N/A"
            a10 = f"{sd['all10_macro_dice']:6.2f}" if sd["all10_macro_dice"] is not None else "   N/A"
            dicl = f"{sd['delta_icl_all10']:+6.2f}" if sd.get("delta_icl_all10") is not None else "   N/A"
            assd = f"{sd['all10_macro_assd_px']:7.1f}" if sd["all10_macro_assd_px"] is not None else "    N/A"
            sw = f"{sd['switch_net_gain']:+6.2f}" if sd.get("switch_net_gain") is not None else "   N/A"
            print(
                f"{model:24s} | {k_str:>4s} | {o9} | {pa} | {a10} | {dicl} | {assd} | "
                f"{sd['fail_rate_pct']:5.1f} | {sd['empty_mask_rate_pct']:6.1f} | {sw} | {mdata['total_cost_usd']:6.2f}"
            )


if __name__ == "__main__":
    main()

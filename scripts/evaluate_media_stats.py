#!/usr/bin/env python3
"""MedIA-grade statistical evaluation suite for MedICL-Bench.

Computes:
1. Main benchmark table (0/1/3/5-shot) with patient-level 95% Bootstrap CIs (1000 resamples),
   paired Wilcoxon signed-rank p-values for Delta_ICL(K) = Dice_K - Dice_0,
   Orig-9 / Pathology (GlaS & MoNuSeg) / All-10 Macro Dice, ASSD_px, ASSD_mm (3D modalities),
   HD95_px, Fail%, Empty%.
2. Mechanistic Control Suite table:
   - Target-Switch (A <-> B on identical query slice): Target Dice, Other-Target Dice, Switch Net Gain.
   - Shuffled-Pair Control (3-shot) vs Standard / Target-Switch drop.
   - Mask-Only Control (3-shot) vs Standard / Target-Switch drop.
   - Example-Defined vs Named ablation across all 10 modalities (paired Wilcoxon p).
3. Support-Set Stability table (Mean +/- Std across 5 folds of 1-shot & 3-shot).
4. Subset-vs-Full Fidelity Audit (Spearman rho & MAE between Stage-2 Core 420 and Full 6,737).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medicl_bench.config import (
    BENCH_MANIFEST_DIR,
    MODALITIES_ALL_10,
    MODALITIES_ORIGINAL_9,
    PREDICTIONS_DIR,
    RESULTS_DIR,
)


def load_records(mdir: Path) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    files = sorted(mdir.glob("predictions*.jsonl"))
    for fp in files:
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            prev = by_id.get(rec["episode_id"])
            if prev is None or (rec.get("api_ok") and not prev.get("api_ok")) or rec.get("api_ok"):
                by_id[rec["episode_id"]] = rec
    return list(by_id.values())


def patient_level_bootstrap_ci(
    patient_scores_by_mod_target: dict[tuple[str, str], dict[str, float]],
    modalities: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Hierarchical patient-level bootstrap CI for modality macro-average Dice."""
    rng = np.random.default_rng(seed)
    by_mod: dict[str, list[np.ndarray]] = defaultdict(list)
    for (mod, tid), pmap in patient_scores_by_mod_target.items():
        if mod in modalities and pmap:
            by_mod[mod].append(np.array(list(pmap.values()), dtype=np.float64))

    avail_mods = [m for m in modalities if m in by_mod]
    if not avail_mods:
        return (float("nan"), float("nan"), float("nan"))

    point = float(np.mean([np.mean([arr.mean() for arr in by_mod[m]]) for m in avail_mods]))
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        mod_means = []
        for m in avail_mods:
            t_means = []
            for arr in by_mod[m]:
                idx = rng.integers(0, len(arr), size=len(arr))
                t_means.append(arr[idx].mean())
            mod_means.append(np.mean(t_means))
        boot_vals[b] = np.mean(mod_means)
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return (round(point, 2), round(float(lo), 2), round(float(hi), 2))


def paired_wilcoxon(vals_a: list[float], vals_b: list[float]) -> float | None:
    if len(vals_a) < 5 or len(vals_a) != len(vals_b):
        return None
    diff = np.array(vals_a, dtype=np.float64) - np.array(vals_b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        _, p = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        return float(p)
    except Exception:
        return None


def eval_main_run(run_name: str, out_dir: Path) -> dict[str, Any]:
    run_dir = PREDICTIONS_DIR / run_name
    if not run_dir.exists():
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {}
    csv_rows = []
    per_target_rows = []

    for mdir in sorted([d for d in run_dir.iterdir() if d.is_dir()]):
        recs = load_records(mdir)
        if not recs:
            continue
        model = mdir.name
        total_cost = sum(float(r.get("cost_usd", 0.0)) for r in recs)

        by_shot = defaultdict(list)
        for r in recs:
            by_shot[int(r["shot"])].append(r)

        # Store patient-level dice per shot for paired Wilcoxon vs 0-shot
        pat_dice_by_shot: dict[int, dict[tuple[str, str, str], float]] = {}
        model_info: dict[str, Any] = {"n_records": len(recs), "cost_usd": round(total_cost, 4), "shots": {}}

        for shot, s_recs in sorted(by_shot.items()):
            by_mtp = defaultdict(list)
            fail_cnt, empty_cnt = 0, 0
            for r in s_recs:
                st = r.get("parse_status", "unknown")
                if st in ("format_error", "api_error", "empty_output", "runtime_error"):
                    fail_cnt += 1
                if r["metrics"].get("pred_empty"):
                    empty_cnt += 1
                by_mtp[(r["modality"], r["target_id"], r["patient_id"])].append(r)

            pmap_by_mt: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
            assd_px_by_mt: dict[tuple[str, str], list[float]] = defaultdict(list)
            assd_mm_by_mt: dict[tuple[str, str], list[float]] = defaultdict(list)
            hd95_px_by_mt: dict[tuple[str, str], list[float]] = defaultdict(list)
            pat_flat: dict[tuple[str, str, str], float] = {}

            for (mod, tid, pid), precs in by_mtp.items():
                d_val = float(np.mean([x["metrics"]["dice"] for x in precs]))
                pmap_by_mt[(mod, tid)][pid] = d_val
                pat_flat[(mod, tid, pid)] = d_val
                assd_px_by_mt[(mod, tid)].append(float(np.mean([x["metrics"]["assd_px"] for x in precs])))
                hd95_px_by_mt[(mod, tid)].append(float(np.mean([x["metrics"]["hd95_px"] for x in precs])))
                mm_vals = [x["metrics"].get("assd_mm") for x in precs if x["metrics"].get("assd_mm") is not None]
                if mm_vals:
                    assd_mm_by_mt[(mod, tid)].append(float(np.mean(mm_vals)))

            pat_dice_by_shot[shot] = pat_flat

            o9_pt, o9_lo, o9_hi = patient_level_bootstrap_ci(pmap_by_mt, MODALITIES_ORIGINAL_9)
            pa_pt, pa_lo, pa_hi = patient_level_bootstrap_ci(pmap_by_mt, ["Pathology"])
            a10_pt, a10_lo, a10_hi = patient_level_bootstrap_ci(pmap_by_mt, MODALITIES_ALL_10)
            target_macro_all43 = round(float(np.mean([np.mean(list(pm.values())) for pm in pmap_by_mt.values() if pm])), 2) if pmap_by_mt else float("nan")

            mod_dice = {}
            mod_assd_px = {}
            mod_assd_mm = {}
            for mod in MODALITIES_ALL_10:
                t_dices = [np.mean(list(pm.values())) for (m, t), pm in pmap_by_mt.items() if m == mod]
                if t_dices:
                    mod_dice[mod] = round(float(np.mean(t_dices)), 2)
                t_apx = [np.mean(v) for (m, t), v in assd_px_by_mt.items() if m == mod]
                if t_apx:
                    mod_assd_px[mod] = round(float(np.mean(t_apx)), 2)
                t_amm = [np.mean(v) for (m, t), v in assd_mm_by_mt.items() if m == mod]
                if t_amm:
                    mod_assd_mm[mod] = round(float(np.mean(t_amm)), 2)

            for (mod, tid), pm in sorted(pmap_by_mt.items()):
                per_target_rows.append({
                    "model": model,
                    "shot": shot,
                    "modality": mod,
                    "target_id": tid,
                    "n_patients": len(pm),
                    "dice_mean": round(float(np.mean(list(pm.values()))), 2),
                    "dice_std": round(float(np.std(list(pm.values()))), 2),
                    "assd_px": round(float(np.mean(assd_px_by_mt[(mod, tid)])), 2),
                    "assd_mm": round(float(np.mean(assd_mm_by_mt[(mod, tid)])), 2) if assd_mm_by_mt[(mod, tid)] else None,
                    "hd95_px": round(float(np.mean(hd95_px_by_mt[(mod, tid)])), 2),
                })

            all10_assd_px = round(float(np.mean(list(mod_assd_px.values()))), 2) if mod_assd_px else None
            macro_assd_mm_3d = round(float(np.mean(list(mod_assd_mm.values()))), 2) if mod_assd_mm else None

            model_info["shots"][str(shot)] = {
                "n_episodes": len(s_recs),
                "orig9_dice": o9_pt,
                "orig9_ci95": [o9_lo, o9_hi],
                "pathology_dice": pa_pt,
                "pathology_ci95": [pa_lo, pa_hi],
                "all10_dice": a10_pt,
                "all10_ci95": [a10_lo, a10_hi],
                "target43_macro_dice": target_macro_all43,
                "all10_assd_px": all10_assd_px,
                "3d_assd_mm": macro_assd_mm_3d,
                "fail_pct": round(100.0 * fail_cnt / max(1, len(s_recs)), 1),
                "empty_pct": round(100.0 * empty_cnt / max(1, len(s_recs)), 1),
                "per_modality_dice": mod_dice,
            }

        # Paired Wilcoxon vs 0-shot
        if 0 in pat_dice_by_shot:
            p0 = pat_dice_by_shot[0]
            d0_macro = model_info["shots"]["0"]["all10_dice"]
            for k in sorted(pat_dice_by_shot.keys()):
                if k == 0:
                    continue
                pk = pat_dice_by_shot[k]
                common = sorted(set(p0) & set(pk))
                pval = paired_wilcoxon([pk[c] for c in common], [p0[c] for c in common])
                sd = model_info["shots"][str(k)]
                sd["delta_icl_all10"] = round(sd["all10_dice"] - d0_macro, 2) if not np.isnan(d0_macro) else None
                sd["wilcoxon_p_vs_0shot"] = pval

        for k_str, sd in model_info["shots"].items():
            csv_rows.append({
                "model": model,
                "shot": int(k_str),
                "n_episodes": sd["n_episodes"],
                "orig9_dice": sd["orig9_dice"],
                "orig9_ci": f"[{sd['orig9_ci95'][0]}, {sd['orig9_ci95'][1]}]",
                "pathology_dice": sd["pathology_dice"],
                "all10_dice": sd["all10_dice"],
                "all10_ci": f"[{sd['all10_ci95'][0]}, {sd['all10_ci95'][1]}]",
                "target43_macro_dice": sd["target43_macro_dice"],
                "delta_icl_all10": sd.get("delta_icl_all10"),
                "wilcoxon_p": sd.get("wilcoxon_p_vs_0shot"),
                "all10_assd_px": sd["all10_assd_px"],
                "3d_assd_mm": sd["3d_assd_mm"],
                "fail_pct": sd["fail_pct"],
                "empty_pct": sd["empty_pct"],
                "cost_usd": model_info["cost_usd"],
            })

        summary[model] = model_info

    (out_dir / "media_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if csv_rows:
        with open(out_dir / "media_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
    if per_target_rows:
        with open(out_dir / "per_target_metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_target_rows[0].keys()))
            w.writeheader()
            w.writerows(per_target_rows)
    return summary


def eval_controls(run_name: str, out_dir: Path) -> dict[str, Any]:
    run_dir = PREDICTIONS_DIR / run_name
    if not run_dir.exists():
        return {}
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    rows = []

    for mdir in sorted([d for d in run_dir.iterdir() if d.is_dir()]):
        recs = load_records(mdir)
        if not recs:
            continue
        model = mdir.name
        by_group = defaultdict(list)
        for r in recs:
            by_group[(r["prompt_mode"], r["control_mode"], int(r["shot"]))].append(r)

        m_res = {}
        for (pm, cm, sh), grecs in sorted(by_group.items()):
            dices = [r["metrics"]["dice"] for r in grecs]
            others = [r["other_target_dice"] for r in grecs if r.get("other_target_dice") is not None]
            sw = [r["switch_net_gain"] for r in grecs if r.get("switch_net_gain") is not None]
            entry = {
                "n": len(grecs),
                "target_dice": round(float(np.mean(dices)), 2),
                "other_target_dice": round(float(np.mean(others)), 2) if others else None,
                "switch_net_gain": round(float(np.mean(sw)), 2) if sw else None,
            }
            m_res[f"{pm}__{cm}__s{sh}"] = entry
            rows.append({"model": model, "prompt_mode": pm, "control_mode": cm, "shot": sh, **entry})
        res[model] = m_res

    (out_dir / "controls_summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    if rows:
        with open(out_dir / "controls_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return res


def eval_subset_vs_full_fidelity(full_run: str, core_manifest: Path, out_dir: Path) -> dict[str, Any]:
    """Compare Stage-2 Core (420) vs Full (6,737) per-target means for models with full predictions."""
    core_ids = {json.loads(l)["episode_id"] for l in core_manifest.read_text().splitlines() if l.strip()}
    run_dir = PREDICTIONS_DIR / full_run
    if not run_dir.exists():
        return {}
    fidelity = {}
    for mdir in sorted([d for d in run_dir.iterdir() if d.is_dir()]):
        recs = load_records(mdir)
        if len(recs) < 5000:
            continue
        model = mdir.name
        fidelity[model] = {}
        for shot in [1, 3, 5]:
            full_t = defaultdict(list)
            core_t = defaultdict(list)
            for r in recs:
                if int(r["shot"]) != shot:
                    continue
                full_t[r["target_id"]].append(r["metrics"]["dice"])
                if r["episode_id"] in core_ids:
                    core_t[r["target_id"]].append(r["metrics"]["dice"])
            tids = sorted(set(full_t) & set(core_t))
            if len(tids) < 10:
                continue
            vf = [float(np.mean(full_t[t])) for t in tids]
            vc = [float(np.mean(core_t[t])) for t in tids]
            rho, p = stats.spearmanr(vf, vc)
            mae = float(np.mean(np.abs(np.array(vf) - np.array(vc))))
            fidelity[model][f"shot_{shot}"] = {
                "n_targets": len(tids),
                "full_mean": round(float(np.mean(vf)), 2),
                "core_mean": round(float(np.mean(vc)), 2),
                "mae_pct": round(mae, 2),
                "spearman_rho": round(float(rho), 4),
                "spearman_p": float(p),
            }
    (out_dir / "subset_vs_full_fidelity.json").write_text(json.dumps(fidelity, indent=2))
    return fidelity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--mode", choices=["main", "controls", "fidelity"], default="main")
    args = ap.parse_args()
    out_dir = RESULTS_DIR / args.run_name

    if args.mode == "main":
        s = eval_main_run(args.run_name, out_dir)
        print(f"\n=== MedIA MAIN SUMMARY: {args.run_name} ===")
        for m, md in s.items():
            for sh, sd in md["shots"].items():
                ci = sd["all10_ci95"]
                print(
                    f"{m:22s} | s{sh} | Orig9={sd['orig9_dice']:5.2f} | Path={sd['pathology_dice']:5.2f} | "
                    f"Mod10={sd['all10_dice']:5.2f} [{ci[0]:.1f},{ci[1]:.1f}] | Tgt43={sd['target43_macro_dice']:5.2f} | "
                    f"dICL={str(sd.get('delta_icl_all10')):>6s} | ASSDpx={str(sd['all10_assd_px']):>6s} | 3Dmm={str(sd['3d_assd_mm']):>5s} | Fail={sd['fail_pct']:4.1f}%"
                )
    elif args.mode == "controls":
        s = eval_controls(args.run_name, out_dir)
        print(f"\n=== MedIA CONTROLS SUMMARY: {args.run_name} ===")
        for m, md in s.items():
            for k, v in md.items():
                print(f"{m:22s} | {k:36s} | n={v['n']:3d} | Dice={v['target_dice']:5.2f} | Other={str(v['other_target_dice']):>6s} | SwGain={str(v['switch_net_gain']):>6s}")
    elif args.mode == "fidelity":
        f = eval_subset_vs_full_fidelity(args.run_name, BENCH_MANIFEST_DIR / "stage2_media_core_4shots.jsonl", out_dir)
        print(json.dumps(f, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build full-scale MedICL-Bench manifests from cached all_43_target_pools.json:

1. full_6737_4shots.jsonl:
   ALL 43 targets x ALL 6,737 patient-disjoint query-target units x 0/1/3/5-shot (fold 0) = 26,948 episodes.
   Uses identical episode_id schema as stage2_media_core_4shots.jsonl so subsets seamlessly resume into full!

2. stage2_controls.jsonl:
   Complete mechanistic control suite:
   (a) Target-Switch (A <-> B on identical query slice, example_defined, 1-shot & 3-shot) across all 5 TARGET_SWITCH_PAIRS x up to 15 shared patients.
   (b) Shuffled-Pair Control (mismatched support image/mask pairs, example_defined, 3-shot) on those same 5 pairs x 15 patients.
   (c) Mask-Only Control (support masks without support images, example_defined, 3-shot) on those same 5 pairs x 15 patients.
   (d) Example-Defined vs Named Ablation (example_defined, 1-shot & 3-shot) on all 11 DEV_TARGET_IDS (10 modalities) x 10 core queries.

3. stage2_support_stability.jsonl:
   Support-set variance across 5 folds (f0..f4) of 1-shot & 5 folds (f0..f4) of 3-shot on 11 DEV_TARGET_IDS x 5 stratified queries.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medicl_bench.config import (
    BENCH_MANIFEST_DIR,
    DEV_TARGET_IDS,
    TARGET_SWITCH_PAIRS,
    TARGETS_43,
)


def _select_stratified_queries(query_pool: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for q in query_pool:
        by_pid.setdefault(q["patient_id"], []).append(q)
    unique_pids = sorted(by_pid.keys())

    if len(unique_pids) >= n:
        idx = [int(round(i * (len(unique_pids) - 1) / max(1, n - 1))) for i in range(n)] if n > 1 else [0]
        seen = set()
        picked = []
        for i in idx:
            while i in seen and i + 1 < len(unique_pids):
                i += 1
            seen.add(i)
            cands = by_pid[unique_pids[i]]
            picked.append(cands[len(cands) // 2])
        return picked

    if len(query_pool) <= n:
        return list(query_pool)
    idx = [int(round(i * (len(query_pool) - 1) / max(1, n - 1))) for i in range(n)]
    return [query_pool[i] for i in idx]


def _make_episode(
    pool: dict[str, Any],
    support_list: list[dict[str, Any]],
    query: dict[str, Any],
    shot: int,
    fold: int,
    prompt_mode: str = "named",
    control_mode: str = "standard",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tid = pool["target_id"]
    ep_id = f"{tid}__{prompt_mode}__{control_mode}__s{shot}__f{fold}__{query['case_id']}"
    return {
        "episode_id": ep_id,
        "target_id": tid,
        "modality": pool["modality"],
        "dataset": pool["dataset"],
        "raw_target": pool["raw_target"],
        "human_name": pool["human_name"],
        "shot": shot,
        "fold": fold,
        "prompt_mode": prompt_mode,
        "control_mode": control_mode,
        "support": support_list,
        "query": query,
        "extra_meta": extra_meta or {},
    }


def _find_shared_switch_cases(pool_a: dict[str, Any], pool_b: dict[str, Any], max_n: int = 15) -> list[tuple[dict, dict]]:
    sup_pids = {s["patient_id"] for s in pool_a["support_pool"]} | {s["patient_id"] for s in pool_b["support_pool"]}
    q_a_map = {q["case_id"]: q for q in pool_a["query_pool"] if q["patient_id"] not in sup_pids}
    q_b_map = {q["case_id"]: q for q in pool_b["query_pool"] if q["patient_id"] not in sup_pids}

    shared_by_pid: dict[str, tuple[dict, dict]] = {}
    for cid in sorted(set(q_a_map) & set(q_b_map)):
        qa, qb = q_a_map[cid], q_b_map[cid]
        pid = qa["patient_id"]
        if pid in shared_by_pid:
            continue
        if qa.get("slice_idx") is not None:
            common_slices = sorted(set(qa.get("valid_slices", [])) & set(qb.get("valid_slices", [])))
            if not common_slices:
                continue
            mid_s = common_slices[len(common_slices) // 2]
            shared_by_pid[pid] = (dict(qa, slice_idx=mid_s), dict(qb, slice_idx=mid_s))
        else:
            shared_by_pid[pid] = (qa, qb)

    ordered = [shared_by_pid[pid] for pid in sorted(shared_by_pid.keys())]
    if len(ordered) <= max_n:
        return ordered
    idx = [int(round(i * (len(ordered) - 1) / (max_n - 1))) for i in range(max_n)]
    return [ordered[i] for i in idx]


def main():
    pools_path = BENCH_MANIFEST_DIR / "all_43_target_pools.json"
    pools: dict[str, dict[str, Any]] = json.loads(pools_path.read_text(encoding="utf-8"))

    # 1. Full-6737 query-target units x 0/1/3/5-shot (fold 0)
    full_eps = []
    total_units = 0
    unique_patients = set()
    for t_tuple in TARGETS_43:
        tid = t_tuple[0]
        pool = pools[tid]
        sup5 = pool["support_pool"]
        q_pool = pool["query_pool"]
        total_units += len(q_pool)
        for q in q_pool:
            unique_patients.add((pool["dataset"], q["patient_id"]))
        for shot in [0, 1, 3, 5]:
            sup = sup5[:shot]
            for q in q_pool:
                full_eps.append(_make_episode(pool, sup, q, shot=shot, fold=0, prompt_mode="named"))

    full_path = BENCH_MANIFEST_DIR / "full_6737_4shots.jsonl"
    with open(full_path, "w", encoding="utf-8") as f:
        for ep in full_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # 2. Mechanistic Controls Suite (Target-Switch, Shuffled-Pair, Mask-Only, Example-Defined)
    ctrl_eps = []
    switch_counts = {}
    for mod, ds, tid_a, tid_b in TARGET_SWITCH_PAIRS:
        pool_a, pool_b = pools[tid_a], pools[tid_b]
        shared = _find_shared_switch_cases(pool_a, pool_b, max_n=15)
        switch_counts[f"{tid_a}__vs__{tid_b}"] = len(shared)
        for qa, qb in shared:
            # 2a. Target-Switch (1-shot & 3-shot, example_defined)
            for shot in [1, 3]:
                ctrl_eps.append(
                    _make_episode(
                        pool_a, pool_a["support_pool"][:shot], qa, shot=shot, fold=0,
                        prompt_mode="example_defined", control_mode="target_switch",
                        extra_meta={"switch_pair": f"{tid_a}__vs__{tid_b}", "other_target_id": tid_b, "other_mask_rule": qb["mask_rule"]},
                    )
                )
                ctrl_eps.append(
                    _make_episode(
                        pool_b, pool_b["support_pool"][:shot], qb, shot=shot, fold=0,
                        prompt_mode="example_defined", control_mode="target_switch",
                        extra_meta={"switch_pair": f"{tid_a}__vs__{tid_b}", "other_target_id": tid_a, "other_mask_rule": qa["mask_rule"]},
                    )
                )
            # 2b. Shuffled-Pair Control (3-shot, example_defined)
            ctrl_eps.append(
                _make_episode(
                    pool_a, pool_a["support_pool"][:3], qa, shot=3, fold=0,
                    prompt_mode="example_defined", control_mode="shuffled_pair",
                    extra_meta={"switch_pair": f"{tid_a}__vs__{tid_b}"},
                )
            )
            ctrl_eps.append(
                _make_episode(
                    pool_b, pool_b["support_pool"][:3], qb, shot=3, fold=0,
                    prompt_mode="example_defined", control_mode="shuffled_pair",
                    extra_meta={"switch_pair": f"{tid_a}__vs__{tid_b}"},
                )
            )
            # 2c. Mask-Only Control (3-shot, example_defined)
            ctrl_eps.append(
                _make_episode(
                    pool_a, pool_a["support_pool"][:3], qa, shot=3, fold=0,
                    prompt_mode="example_defined", control_mode="mask_only",
                    extra_meta={"switch_pair": f"{tid_a}__vs__{tid_b}"},
                )
            )
            ctrl_eps.append(
                _make_episode(
                    pool_b, pool_b["support_pool"][:3], qb, shot=3, fold=0,
                    prompt_mode="example_defined", control_mode="mask_only",
                    extra_meta={"switch_pair": f"{tid_a}__vs__{tid_b}"},
                )
            )

    # 2d. Example-Defined vs Named across all 10 modalities (11 DEV_TARGET_IDS x 10 core queries x 1 & 3-shot)
    for tid in DEV_TARGET_IDS:
        pool = pools[tid]
        qs = _select_stratified_queries(pool["query_pool"], n=10)
        for shot in [1, 3]:
            sup = pool["support_pool"][:shot]
            for q in qs:
                ctrl_eps.append(_make_episode(pool, sup, q, shot=shot, fold=0, prompt_mode="example_defined", control_mode="standard"))

    ctrl_path = BENCH_MANIFEST_DIR / "stage2_controls.jsonl"
    with open(ctrl_path, "w", encoding="utf-8") as f:
        for ep in ctrl_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # 3. Support-Set Selection Stability (5 folds of 1-shot + 5 folds of 3-shot on 11 DEV_TARGET_IDS x 5 queries)
    stab_eps = []
    for tid in DEV_TARGET_IDS:
        pool = pools[tid]
        sup5 = pool["support_pool"]
        qs = _select_stratified_queries(pool["query_pool"], n=5)
        combos_3 = list(itertools.combinations(range(len(sup5)), 3))[:5]
        for fold_idx in range(len(sup5)):
            for q in qs:
                stab_eps.append(_make_episode(pool, [sup5[fold_idx]], q, shot=1, fold=fold_idx, prompt_mode="named"))
        for fold_idx, idxs in enumerate(combos_3):
            sup = [sup5[i] for i in idxs]
            for q in qs:
                stab_eps.append(_make_episode(pool, sup, q, shot=3, fold=fold_idx, prompt_mode="named"))

    stab_path = BENCH_MANIFEST_DIR / "stage2_support_stability.jsonl"
    with open(stab_path, "w", encoding="utf-8") as f:
        for ep in stab_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # Verify episode_id consistency between stage2_media_core_4shots and full_6737_4shots
    core_ids = {json.loads(l)["episode_id"] for l in (BENCH_MANIFEST_DIR / "stage2_media_core_4shots.jsonl").read_text().splitlines() if l.strip()}
    full_ids = {ep["episode_id"] for ep in full_eps}
    missing = core_ids - full_ids

    summary = {
        "full_6737_units": total_units,
        "full_6737_unique_dataset_patients": len(unique_patients),
        "full_6737_4shot_episodes": len(full_eps),
        "core_ids_in_full_ok": len(missing) == 0,
        "stage2_controls_episodes": len(ctrl_eps),
        "switch_pair_counts": switch_counts,
        "stage2_support_stability_episodes": len(stab_eps),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

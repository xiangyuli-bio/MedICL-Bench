#!/usr/bin/env python3
"""Build unified deterministic 43-target benchmark manifests (Stage-1 Dev, Stage-2 MedIA Core, Target-Switch)."""

from __future__ import annotations

import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medicl_bench.config import (
    BENCH_MANIFEST_DIR,
    DEV_TARGET_IDS,
    REMOTE_DATA_ROOT,
    LOCAL_PATHOLOGY_EP_DIR,
    TARGET_BY_ID,
    TARGET_SWITCH_PAIRS,
    TARGETS_43,
)


def _fetch_original_1shot_lines(ep_dir_name: str, target_id: str) -> list[dict[str, Any]]:
    if ep_dir_name == "LOCAL":
        p = LOCAL_PATHOLOGY_EP_DIR / target_id / f"{target_id}_1shot_seed42.jsonl"
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    base = f"{REMOTE_DATA_ROOT}/01episodes/{ep_dir_name}/{target_id}"
    mdirs = subprocess.check_output(["rclone", "lsf", base, "--dirs-only"], text=True).strip().splitlines()
    # Prefer dinov3, else first available model directory
    chosen_m = "dinov3" if any(m.rstrip("/") == "dinov3" for m in mdirs) else mdirs[0].rstrip("/")
    files = subprocess.check_output(["rclone", "lsf", f"{base}/{chosen_m}"], text=True).strip().splitlines()
    jsonl_files = [f for f in files if f.endswith(".jsonl")]
    assert jsonl_files, f"No jsonl found in {base}/{chosen_m}"
    raw = subprocess.check_output(["rclone", "cat", f"{base}/{chosen_m}/{jsonl_files[0]}"], text=True)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _extract_pools_from_1shot(lines: list[dict[str, Any]], target_info: dict[str, Any]) -> dict[str, Any]:
    """Recover the exact 5-case support pool (ordered by fold 0..4) and unique query list from 1-shot episode jsonl."""
    support_by_fold: dict[int, dict[str, Any]] = {}
    queries_by_case: dict[str, dict[str, Any]] = {}

    for ep in lines:
        fold = int(ep["metadata"]["fold"])
        if fold not in support_by_fold and ep.get("support"):
            support_by_fold[fold] = ep["support"][0]
        q = ep["query"]
        q_key = q["case_id"]
        if q_key not in queries_by_case:
            queries_by_case[q_key] = q

    support_pool = [support_by_fold[k] for k in sorted(support_by_fold.keys())]
    sup_pids = {s["patient_id"] for s in support_pool}
    # Preserve deterministic sorted order by (patient_id, case_id), enforce strict patient disjointness
    query_pool = [
        q for q in queries_by_case.values()
        if q["patient_id"] not in sup_pids
    ]
    query_pool.sort(key=lambda x: (x["patient_id"], x["case_id"]))

    return {
        **target_info,
        "support_pool": support_pool,
        "query_pool_count": len(query_pool),
        "query_pool": query_pool,
    }


def _select_stratified_queries(query_pool: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Deterministically select up to n patient-unique queries evenly spaced across sorted query_pool."""
    # First deduplicate by patient_id (for datasets with multiple FOVs per patient like GlaS)
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for q in query_pool:
        by_pid.setdefault(q["patient_id"], []).append(q)
    unique_pids = sorted(by_pid.keys())

    if len(unique_pids) >= n:
        idx = [int(round(i * (len(unique_pids) - 1) / max(1, n - 1))) for i in range(n)] if n > 1 else [0]
        # Ensure strictly unique indices
        seen = set()
        picked = []
        for i in idx:
            while i in seen and i + 1 < len(unique_pids):
                i += 1
            seen.add(i)
            pid = unique_pids[i]
            # Pick middle FOV of this patient
            cands = by_pid[pid]
            picked.append(cands[len(cands) // 2])
        return picked

    # Fewer unique patients than n (e.g. duke_DME with 5 patients)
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


def main():
    BENCH_MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    pools_cache_path = BENCH_MANIFEST_DIR / "all_43_target_pools.json"

    pools: dict[str, dict[str, Any]] = {}
    for t_tuple in TARGETS_43:
        tid = t_tuple[0]
        t_info = TARGET_BY_ID[tid]
        print(f"Fetching episode pool: {tid} ({t_info['modality']}) ...", flush=True)
        lines = _fetch_original_1shot_lines(t_info["episode_source"], tid)
        pool = _extract_pools_from_1shot(lines, t_info)
        pools[tid] = pool
        print(f"  -> support_pool={len(pool['support_pool'])}, query_pool={pool['query_pool_count']}", flush=True)

    # Save compact summary + full pools
    with open(pools_cache_path, "w", encoding="utf-8") as f:
        json.dump(pools, f, ensure_ascii=False)

    # ------------------------------------------------------------------
    # 1. Stage-1 Dev Subset:
    #    11 representative targets covering all 10 modalities (incl. GlaS + MoNuSeg)
    #    x 2 patient-independent queries x 0/1/3/5-shot (fold 0) = 88 episodes
    #    (plus example_defined 1-shot & 3-shot on 1 query/target = 22 episodes? Keep main dev clean: 88 episodes!)
    # ------------------------------------------------------------------
    dev_episodes = []
    for tid in DEV_TARGET_IDS:
        pool = pools[tid]
        sup5 = pool["support_pool"]
        assert len(sup5) >= 5, f"{tid} has only {len(sup5)} support cases"
        dev_queries = _select_stratified_queries(pool["query_pool"], n=2)
        for shot in [0, 1, 3, 5]:
            sup = sup5[:shot]
            for q in dev_queries:
                dev_episodes.append(_make_episode(pool, sup, q, shot=shot, fold=0, prompt_mode="named"))

    dev_path = BENCH_MANIFEST_DIR / "stage1_dev_88.jsonl"
    with open(dev_path, "w", encoding="utf-8") as f:
        for ep in dev_episodes:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # 2. Stage-1 Dev Target-Switch Mini-Probe (Same Query Image, A <-> B under example_defined!)
    #    Pairs: word (liver <-> spleen) & refuge (optic_disc <-> optic_cup)
    #    Find 2 shared query cases with non-empty BOTH masks -> 1-shot & 3-shot -> 16 episodes
    # ------------------------------------------------------------------
    dev_switch_eps = []
    for mod, ds, tid_a, tid_b in [("CT", "word", "word_liver", "word_spleen"), ("Fundus", "refuge", "refuge_optic_disc", "refuge_optic_cup")]:
        pool_a = pools[tid_a]
        pool_b = pools[tid_b]
        sup_pids = {s["patient_id"] for s in pool_a["support_pool"]} | {s["patient_id"] for s in pool_b["support_pool"]}
        q_a_map = {q["case_id"]: q for q in pool_a["query_pool"] if q["patient_id"] not in sup_pids}
        q_b_map = {q["case_id"]: q for q in pool_b["query_pool"] if q["patient_id"] not in sup_pids}
        # For 3D CT word, pick query cases where slice_idx is valid for BOTH targets!
        shared = []
        for cid in sorted(set(q_a_map) & set(q_b_map)):
            qa, qb = q_a_map[cid], q_b_map[cid]
            if qa.get("slice_idx") is not None:
                common_slices = sorted(set(qa.get("valid_slices", [])) & set(qb.get("valid_slices", [])))
                if not common_slices:
                    continue
                mid_s = common_slices[len(common_slices) // 2]
                qa_fix = dict(qa, slice_idx=mid_s)
                qb_fix = dict(qb, slice_idx=mid_s)
                shared.append((qa_fix, qb_fix))
            else:
                shared.append((qa, qb))
        picked_pairs = shared[:2]
        for qa, qb in picked_pairs:
            for shot in [1, 3]:
                dev_switch_eps.append(
                    _make_episode(
                        pool_a, pool_a["support_pool"][:shot], qa, shot=shot, fold=0,
                        prompt_mode="example_defined", control_mode="target_switch",
                        extra_meta={"switch_pair": f"{tid_a}__vs__{tid_b}", "other_target_id": tid_b, "other_mask_rule": qb["mask_rule"]},
                    )
                )
                dev_switch_eps.append(
                    _make_episode(
                        pool_b, pool_b["support_pool"][:shot], qb, shot=shot, fold=0,
                        prompt_mode="example_defined", control_mode="target_switch",
                        extra_meta={"switch_pair": f"{tid_a}__vs__{tid_b}", "other_target_id": tid_a, "other_mask_rule": qa["mask_rule"]},
                    )
                )

    dev_switch_path = BENCH_MANIFEST_DIR / "stage1_dev_target_switch_16.jsonl"
    with open(dev_switch_path, "w", encoding="utf-8") as f:
        for ep in dev_switch_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # 3. Stage-2 MedIA Core Subset (43 targets x up to 10 patient-independent queries x 0/1/3/5-shot fold 0)
    # ------------------------------------------------------------------
    core_queries_summary = []
    stage2_core_eps = []
    for t_tuple in TARGETS_43:
        tid = t_tuple[0]
        pool = pools[tid]
        sup5 = pool["support_pool"]
        qs = _select_stratified_queries(pool["query_pool"], n=10)
        core_queries_summary.append({
            "target_id": tid,
            "modality": pool["modality"],
            "dataset": pool["dataset"],
            "n_core_queries": len(qs),
            "n_full_queries": pool["query_pool_count"],
        })
        for shot in [0, 1, 3, 5]:
            sup = sup5[:shot]
            for q in qs:
                stage2_core_eps.append(_make_episode(pool, sup, q, shot=shot, fold=0, prompt_mode="named"))

    stage2_path = BENCH_MANIFEST_DIR / "stage2_media_core_4shots.jsonl"
    with open(stage2_path, "w", encoding="utf-8") as f:
        for ep in stage2_core_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    summary = {
        "total_targets": len(pools),
        "stage1_dev_episodes": len(dev_episodes),
        "stage1_dev_target_switch_episodes": len(dev_switch_eps),
        "stage2_core_total_queries": sum(x["n_core_queries"] for x in core_queries_summary),
        "stage2_core_4shot_episodes": len(stage2_core_eps),
        "per_target": core_queries_summary,
    }
    with open(BENCH_MANIFEST_DIR / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Manifest Build Complete ===")
    print(f"Total targets: {summary['total_targets']}")
    print(f"Stage-1 Dev: {summary['stage1_dev_episodes']} episodes -> {dev_path}")
    print(f"Stage-1 Dev Target-Switch: {summary['stage1_dev_target_switch_episodes']} episodes -> {dev_switch_path}")
    print(f"Stage-2 MedIA Core: {summary['stage2_core_total_queries']} queries ({summary['stage2_core_4shot_episodes']} episodes) -> {stage2_path}")


if __name__ == "__main__":
    main()

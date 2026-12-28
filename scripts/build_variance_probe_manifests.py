#!/usr/bin/env python3
"""Build tiny, ultra-low-cost variance-decomposition probe manifests:
  1. stage2_order_reversed_11.jsonl: 11 DEV_TARGET_IDS (all 10 modalities) x 1 case x 3-shot
     with strictly reversed support order [s2, s1, s0] vs standard [s0, s1, s2].
  2. stage2_stochasticity_20.jsonl: 10 modalities x 1 case x 3-shot x 2 extra independent
     repeats (r1, r2; combined with r0 from stage2_lean_151 -> full 3-repeat generative std).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from medicl_bench.config import BENCH_MANIFEST_DIR, DEV_TARGET_IDS, MODALITIES_ALL_10


def main():
    lean_eps = [json.loads(l) for l in (BENCH_MANIFEST_DIR / "stage2_lean_151_4shots.jsonl").read_text().splitlines() if l.strip()]

    # 1. Order-reversed 3-shot across 11 DEV_TARGET_IDS (all 10 modalities)
    order_eps = []
    for tid in DEV_TARGET_IDS:
        base = next(e for e in lean_eps if e["target_id"] == tid and int(e["shot"]) == 3)
        ep = copy.deepcopy(base)
        ep["support"] = list(reversed(ep["support"]))
        ep["control_mode"] = "order_reversed"
        ep["base_episode_id"] = base["episode_id"]
        ep["episode_id"] = base["episode_id"].replace("__standard__", "__order_reversed__")
        order_eps.append(ep)

    out_ord = BENCH_MANIFEST_DIR / "stage2_order_reversed_11.jsonl"
    out_ord.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in order_eps) + "\n", encoding="utf-8")

    # 2. Generative stochasticity (2 extra repeats r1, r2 on 10 modalities -> 3 repeats total with r0)
    stoch_eps = []
    seen_mod = set()
    for tid in DEV_TARGET_IDS:
        base = next(e for e in lean_eps if e["target_id"] == tid and int(e["shot"]) == 3)
        if base["modality"] in seen_mod:
            continue
        seen_mod.add(base["modality"])
        for rep in (1, 2):
            ep = copy.deepcopy(base)
            ep["control_mode"] = f"stoch_rep{rep}"
            ep["repeat_idx"] = rep
            ep["base_episode_id"] = base["episode_id"]
            ep["episode_id"] = base["episode_id"].replace("__standard__", f"__stoch_rep{rep}__")
            stoch_eps.append(ep)

    out_st = BENCH_MANIFEST_DIR / "stage2_stochasticity_20.jsonl"
    out_st.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in stoch_eps) + "\n", encoding="utf-8")
    print(f"Wrote {len(order_eps)} eps -> {out_ord}")
    print(f"Wrote {len(stoch_eps)} eps -> {out_st}")


if __name__ == "__main__":
    main()

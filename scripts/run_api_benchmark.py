#!/usr/bin/env python3
"""Run TeamoRouter commercial API models (GPT-6.3 Astra, Gemini 4 Neon, Nano Banana 3, GPT-Image-2.6 Sunburst).

Features:
  - Prompt-cache-optimal ordering (groups episodes by identical support prefix).
  - Atomic checkpointing & resume (never re-bills completed episodes).
  - Hard USD budget circuit-breaker (--max-cost-usd).
  - Saves binary prediction masks (.png), raw generated images (for image-gen models), and full JSONL logs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medicl_bench.api_clients import DiscoveryClient, TeamoRouterClient
from medicl_bench.config import MODEL_REGISTRY, PREDICTIONS_DIR
from medicl_bench.contour_codec import parse_vlm_contour_response
from medicl_bench.data_io import load_case_2d, load_manifest_index
from medicl_bench.mask_postproc import (
    extract_binary_mask_from_generated_image,
    mask_bool_to_bw_pil,
    rgb_array_to_pil,
)
from medicl_bench.metrics import compute_binary_metrics
from medicl_bench.prompts import (
    build_image_gen_instruction,
    build_vlm_system_prompt,
    build_vlm_task_instruction,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="Path to episode JSONL manifest")
    ap.add_argument("--models", nargs="+", default=["gpt-6.3-astra", "gemini-4-neon", "gemini-nano-banana-3", "gpt-image-2.6-sunburst"])
    ap.add_argument("--run-name", required=True, help="Subdirectory name under predictions/")
    ap.add_argument("--max-cost-usd", type=float, default=12.0, help="Hard USD spend cap for this invocation")
    ap.add_argument("--max-side", type=int, default=512, help="Max image side sent to API models")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent API requests per model")
    ap.add_argument("--limit", type=int, default=0, help="Optional episode limit for quick testing")
    args = ap.parse_args()

    episodes = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        episodes = episodes[: args.limit]

    # Sort for maximum prompt-cache hit rate (group identical support prefixes consecutively)
    episodes.sort(
        key=lambda e: (e["target_id"], e["prompt_mode"], e["control_mode"], e["shot"], e["fold"], e["query"]["case_id"])
    )

    datasets = sorted({e["dataset"] for e in episodes})
    manifest_indices = {ds: load_manifest_index(ds) for ds in datasets}

    client = None
    discovery_client = None
    needed_backends = {MODEL_REGISTRY[mk]["backend"] for mk in args.models}
    if any(b.startswith("teamorouter_") for b in needed_backends):
        client = TeamoRouterClient()
    if "discovery_openai_chat" in needed_backends:
        discovery_client = DiscoveryClient()
    total_spend_lock = threading.Lock()
    total_spend = {"usd": 0.0}
    budget_exceeded = threading.Event()

    for model_key in args.models:
        if budget_exceeded.is_set():
            print(f"[BUDGET] Stopping before model {model_key}; total spend=${total_spend['usd']:.4f}", flush=True)
            break

        mcfg = MODEL_REGISTRY[model_key]
        backend = mcfg["backend"]
        model_id = mcfg["model_id"]
        out_dir = PREDICTIONS_DIR / args.run_name / model_key
        mask_dir = out_dir / "masks"
        raw_img_dir = out_dir / "raw_images"
        mask_dir.mkdir(parents=True, exist_ok=True)
        if mcfg["group"] == "image_gen":
            raw_img_dir.mkdir(parents=True, exist_ok=True)

        log_path = out_dir / "predictions.jsonl"
        completed: set[str] = set()
        if log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("api_ok"):
                    completed.add(rec["episode_id"])

        pending = [e for e in episodes if e["episode_id"] not in completed]
        print(
            f"\n=== Model: {model_key} ({model_id}) | total={len(episodes)}, done={len(completed)}, pending={len(pending)} ===",
            flush=True,
        )
        if not pending:
            continue

        write_lock = threading.Lock()
        counters = {"done": 0, "ok": 0, "fail": 0, "model_usd": 0.0}

        def process_one(ep: dict[str, Any]) -> None:
            if budget_exceeded.is_set():
                return
            ep_id = ep["episode_id"]
            ds = ep["dataset"]
            mod = ep["modality"]
            shot = int(ep["shot"])
            prompt_mode = ep["prompt_mode"]
            control_mode = ep["control_mode"]
            q_entry = ep["query"]
            m_idx = manifest_indices[ds]

            q_mrec = m_idx.get(q_entry["sample_id"]) or m_idx.get(q_entry["case_id"])
            q_rgb, gt_mask, spacing_yx = load_case_2d(q_entry, modality=mod, manifest_rec=q_mrec)
            qh, qw = gt_mask.shape
            q_pil = rgb_array_to_pil(q_rgb, max_side=args.max_side)

            support_items = []
            for s_entry in ep["support"]:
                s_mrec = m_idx.get(s_entry["sample_id"]) or m_idx.get(s_entry["case_id"])
                s_rgb, s_mask, _ = load_case_2d(s_entry, modality=mod, manifest_rec=s_mrec)
                s_img_pil = None if control_mode == "mask_only" else rgb_array_to_pil(s_rgb, max_side=args.max_side)
                s_mask_pil = mask_bool_to_bw_pil(s_mask, max_side=args.max_side)
                support_items.append((s_img_pil, s_mask_pil))

            # Optional shuffled-pair control: circular shift support masks by 1
            if control_mode == "shuffled_pair" and len(support_items) > 1:
                imgs_only = [x[0] for x in support_items]
                masks_only = [x[1] for x in support_items]
                masks_only = masks_only[1:] + masks_only[:1]
                support_items = list(zip(imgs_only, masks_only))

            api_ok = False
            parse_info: dict[str, Any] = {}
            api_meta: dict[str, Any] = {}
            pred_mask = np.zeros((qh, qw), dtype=bool)
            err_msg = ""

            try:
                if backend == "teamorouter_openai_chat":
                    sys_p = build_vlm_system_prompt()
                    inst = build_vlm_task_instruction(mod, ep["human_name"], shot, prompt_mode, control_mode)
                    res = client.call_openai_vlm(model_id, sys_p, inst, support_items, q_pil)
                    api_ok = True
                    api_meta = {k: res[k] for k in ["usage", "cost_usd", "latency_sec", "finish_reason"]}
                    pred_mask, parse_info = parse_vlm_contour_response(res["raw_text"], qh, qw)
                    parse_info["raw_text_preview"] = res["raw_text"][:300]
                elif backend == "teamorouter_gemini_text":
                    sys_p = build_vlm_system_prompt()
                    inst = build_vlm_task_instruction(mod, ep["human_name"], shot, prompt_mode, control_mode)
                    res = client.call_gemini_vlm(model_id, sys_p, inst, support_items, q_pil)
                    api_ok = True
                    api_meta = {k: res[k] for k in ["usage", "cost_usd", "latency_sec", "finish_reason"]}
                    pred_mask, parse_info = parse_vlm_contour_response(res["raw_text"], qh, qw)
                    parse_info["raw_text_preview"] = res["raw_text"][:300]
                elif backend == "teamorouter_gemini_image":
                    inst = build_image_gen_instruction(mod, ep["human_name"], shot, prompt_mode, control_mode)
                    res = client.call_gemini_image_gen(model_id, inst, support_items, q_pil)
                    api_ok = True
                    api_meta = {k: res[k] for k in ["usage", "cost_usd", "latency_sec", "finish_reason"]}
                    if res["image"] is not None:
                        res["image"].save(raw_img_dir / f"{ep_id}.png")
                        pred_mask = extract_binary_mask_from_generated_image(res["image"], qh, qw)
                        parse_info = {"status": "ok" if pred_mask.any() else "empty_mask", "gen_size": list(res["image"].size)}
                    else:
                        parse_info = {"status": "empty_output", "error": "no_image_returned"}
                elif backend == "teamorouter_openai_image":
                    inst = build_image_gen_instruction(mod, ep["human_name"], shot, prompt_mode, control_mode)
                    res = client.call_openai_image_gen(model_id, inst, support_items, q_pil)
                    api_ok = True
                    api_meta = {k: res[k] for k in ["usage", "cost_usd", "latency_sec", "finish_reason"]}
                    if res["image"] is not None:
                        res["image"].save(raw_img_dir / f"{ep_id}.png")
                        pred_mask = extract_binary_mask_from_generated_image(res["image"], qh, qw)
                        parse_info = {"status": "ok" if pred_mask.any() else "empty_mask", "gen_size": list(res["image"].size)}
                    else:
                        parse_info = {"status": "empty_output", "error": "no_image_returned"}
                elif backend == "discovery_openai_chat":
                    sys_p = build_vlm_system_prompt()
                    inst = build_vlm_task_instruction(mod, ep["human_name"], shot, prompt_mode, control_mode)
                    res = discovery_client.call_vlm(
                        model_id, sys_p, inst, support_items, q_pil, extra_payload=mcfg.get("extra_payload")
                    )
                    api_ok = True
                    api_meta = {k: res[k] for k in ["usage", "cost_usd", "latency_sec", "finish_reason"]}
                    pred_mask, parse_info = parse_vlm_contour_response(res["raw_text"], qh, qw)
                    parse_info["raw_text_preview"] = res["raw_text"][:300]
                else:
                    raise ValueError(f"Unsupported API backend: {backend}")
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                parse_info = {"status": "api_error", "error": err_msg}

            # Save predicted binary mask PNG
            mask_path = mask_dir / f"{ep_id}.png"
            Image.fromarray((pred_mask.astype(np.uint8)) * 255, mode="L").save(mask_path)

            metrics = compute_binary_metrics(pred_mask, gt_mask, spacing_yx=spacing_yx)

            # For target_switch episodes, also compute Dice against the OTHER target on the exact same slice!
            other_dice = None
            if control_mode == "target_switch" and ep.get("extra_meta", {}).get("other_mask_rule"):
                other_entry = dict(q_entry, mask_rule=ep["extra_meta"]["other_mask_rule"])
                _, other_gt, _ = load_case_2d(other_entry, modality=mod, manifest_rec=q_mrec)
                other_m = compute_binary_metrics(pred_mask, other_gt, spacing_yx=spacing_yx)
                other_dice = round(other_m["dice"], 4)

            cost = float(api_meta.get("cost_usd", 0.0))
            record = {
                "episode_id": ep_id,
                "model": model_key,
                "model_id": model_id,
                "modality": mod,
                "dataset": ds,
                "target_id": ep["target_id"],
                "case_id": q_entry["case_id"],
                "patient_id": q_entry["patient_id"],
                "shot": shot,
                "fold": ep["fold"],
                "prompt_mode": prompt_mode,
                "control_mode": control_mode,
                "api_ok": api_ok,
                "parse_status": parse_info.get("status", "unknown"),
                "parse_info": parse_info,
                "metrics": metrics,
                "other_target_dice": other_dice,
                "switch_net_gain": round(metrics["dice"] - other_dice, 4) if other_dice is not None else None,
                "cost_usd": round(cost, 6),
                "latency_sec": api_meta.get("latency_sec"),
                "finish_reason": api_meta.get("finish_reason"),
                "usage": api_meta.get("usage"),
                "error": err_msg,
                "mask_path": str(mask_path),
            }

            with write_lock:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                counters["done"] += 1
                if api_ok:
                    counters["ok"] += 1
                else:
                    counters["fail"] += 1
                counters["model_usd"] += cost

            with total_spend_lock:
                total_spend["usd"] += cost
                if total_spend["usd"] >= args.max_cost_usd:
                    budget_exceeded.set()

            if counters["done"] % 10 == 0 or counters["done"] == len(pending) or not api_ok:
                print(
                    f"  [{model_key}] {counters['done']}/{len(pending)} | "
                    f"ep={ep_id} | status={record['parse_status']} | dice={metrics['dice']:.1f}% | "
                    f"cost=${cost:.4f} (run_total=${total_spend['usd']:.3f})"
                    + (f" ERR={err_msg[:120]}" if err_msg else ""),
                    flush=True,
                )

        # Execute with bounded thread pool
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_one, ep) for ep in pending]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

        print(
            f"=== Finished {model_key}: ok={counters['ok']}, fail={counters['fail']}, "
            f"model_cost=${counters['model_usd']:.4f}, total_run_cost=${total_spend['usd']:.4f} ===",
            flush=True,
        )


if __name__ == "__main__":
    main()

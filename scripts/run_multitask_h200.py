#!/usr/bin/env python3
"""H200 local open-weight runner for Task 1 (Classification + Symbol-Remap/Label-Flip),
Task 2A (Direct BBox-ICL), and Task 4A (3D Negative-Slice Hallucination Rejection).

Zero API cost ($0). Supports:
  - medgemma-2-e4b, qwen3-vl-8b, qwen3-vl-32b (Task 1, Task 2A, Task 4A)
  - universeg, seggpt (Task 4A negative-slice safety)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medicl_bench.config import ROOT_DIR, MODEL_REGISTRY, PREDICTIONS_DIR
from medicl_bench.contour_codec import parse_vlm_contour_response
from medicl_bench.data_io import load_case_2d, load_manifest_index
from medicl_bench.mask_postproc import mask_bool_to_bw_pil, rgb_array_to_pil
from medicl_bench.prompts import build_vlm_system_prompt, build_vlm_task_instruction
from scripts.run_multitask import (
    _compute_box_metrics,
    _draw_boxes_overlay,
    _mask_to_gt_boxes_norm,
    _parse_cls_label,
    _parse_det_boxes,
)
from scripts.run_open_models_h200 import Case2DLRUCache, _run_seggpt, _run_universeg


def _gen_hf_vlm(mdl, proc, sys_p: str, items: list[tuple[str, Any]], max_new_tokens: int) -> str:
    content: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for txt, img in items:
        if txt:
            content.append({"type": "text", "text": txt})
        if img is not None:
            content.append({"type": "image", "image": img})
            images.append(img)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": sys_p}]},
        {"role": "user", "content": content},
    ]
    prompt_text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[prompt_text], images=images, return_tensors="pt", padding=True).to(mdl.device)
    with torch.no_grad():
        gen_ids = mdl.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05)
    new_ids = gen_ids[:, inputs["input_ids"].shape[1] :]
    return proc.batch_decode(new_ids, skip_special_tokens=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["task1_cls", "task2_det", "task4_neg_safety"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True, choices=["medgemma-2-e4b", "qwen3-vl-8b", "qwen3-vl-32b", "universeg", "seggpt"])
    ap.add_argument("--model-path", default="")
    ap.add_argument("--max-side", type=int, default=512)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = args.model_path or MODEL_REGISTRY[args.model]["model_id"]
    episodes = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]

    out_dir = PREDICTIONS_DIR / args.task / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "predictions.jsonl"
    done = set()
    if log_path.exists():
        for l in log_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get("api_ok"):
                    done.add(r["episode_id"])
    pending = [e for e in episodes if e["episode_id"] not in done]
    print(f"[{args.task}|{args.model}] total={len(episodes)} done={len(done)} pending={len(pending)}", flush=True)
    if not pending:
        return

    datasets = set()
    for e in pending:
        datasets.add(e["dataset"])
        for s in e.get("support", []):
            if s.get("dataset"):
                datasets.add(s["dataset"])
    manifest_indices = {ds: load_manifest_index(ds) for ds in sorted(datasets)}
    cache = Case2DLRUCache(maxsize=512)

    loaded: Any = None
    if args.model == "universeg":
        u_dir = Path(args.model_path) if args.model_path else (ROOT_DIR / "models/UniverSeg")
        sys.path.insert(0, str(u_dir))
        from universeg import universeg
        mdl = universeg(pretrained=False)
        mdl.load_state_dict(torch.load(str(u_dir / "universeg_v1_nf64_ss64_STA.pt"), map_location="cpu"), strict=True)
        loaded = mdl.to(device).eval()
    elif args.model == "seggpt":
        from transformers import SegGptForImageSegmentation, SegGptImageProcessor
        loaded = (
            SegGptForImageSegmentation.from_pretrained(model_id, local_files_only=True).to(device).eval(),
            SegGptImageProcessor.from_pretrained(model_id, local_files_only=True),
        )
    elif args.model in ("qwen3-vl-8b", "qwen3-vl-32b"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        mdl = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to(device).eval()
        loaded = (mdl, proc)
    elif args.model == "medgemma-2-e4b":
        from transformers import AutoModelForImageTextToText, AutoProcessor
        proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        mdl = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, local_files_only=True
        ).to(device).eval()
        loaded = (mdl, proc)

    for idx, ep in enumerate(pending, start=1):
        ep_id, mod, ds = ep["episode_id"], ep["modality"], ep["dataset"]
        q_entry = ep["query"]
        q_ds = q_entry.get("dataset", ds)
        q_mrec = manifest_indices[q_ds].get(q_entry["sample_id"]) or manifest_indices[q_ds].get(q_entry["case_id"])
        q_rgb, gt_mask, _ = cache.get_or_load(q_entry, modality=mod, manifest_rec=q_mrec)
        qh, qw = gt_mask.shape
        q_pil = rgb_array_to_pil(q_rgb, max_side=args.max_side)

        t0 = time.time()
        ok, err_msg = False, ""
        rec_extra: dict[str, Any] = {}
        try:
            if args.task == "task1_cls":
                mdl, proc = loaded
                cnames, cmode = ep["class_names"], ep["control_mode"]
                sys_p = 'You are a precise medical image classification assistant. Return ONLY valid JSON: {"label": "<one_of_allowed_classes>"}.'
                if cmode in ("symbol_remap", "label_flip"):
                    inst = f"Follow the visual-to-label mapping defined strictly by the Support Examples below (ignore prior naming conventions if they conflict). Classify the Query {mod} image into exactly one of: {cnames}. Return ONLY JSON: {{\"label\": \"...\"}}."
                else:
                    t_desc = f"whether {ep['target_human_name']} is present or absent" if ep.get("target_human_name") else "its diagnostic class"
                    inst = f"Classify the Query {mod} medical image ({t_desc}) into exactly one of: {cnames}. " + ("Use the Support Examples as visual reference. " if ep["support"] else "") + 'Return ONLY JSON: {"label": "..."}.'
                items = [(inst, None)]
                for s_i, s in enumerate(ep["support"], start=1):
                    s_ds = s.get("dataset", ds)
                    s_mrec = manifest_indices[s_ds].get(s["sample_id"]) or manifest_indices[s_ds].get(s["case_id"])
                    s_rgb, _, _ = cache.get_or_load(s, modality=mod, manifest_rec=s_mrec)
                    items.append((f"Support Example {s_i} -> Label: {s['shown_label']}", rgb_array_to_pil(s_rgb, max_side=args.max_side)))
                items.append(("Query Image -> Return JSON label:", q_pil))
                raw_txt = _gen_hf_vlm(mdl, proc, sys_p, items, max_new_tokens=96)
                pred_lbl, st = _parse_cls_label(raw_txt, cnames)
                ok = True
                rec_extra = {
                    "task_id": ep["task_id"], "control_mode": cmode, "shot": ep["shot_per_class"],
                    "gt_label": ep["gt_label"], "expected_label": ep["expected_label"], "pred_label": pred_lbl,
                    "correct": int(pred_lbl == ep["expected_label"]), "follows_original_gt": int(pred_lbl == ep["gt_label"]),
                    "parse_status": st, "raw_preview": raw_txt[:200],
                }

            elif args.task == "task2_det":
                mdl, proc = loaded
                shot, pm, cm = int(ep["shot"]), ep["prompt_mode"], ep["control_mode"]
                sys_p = 'You are a medical object detection assistant. Return ONLY valid JSON: {"boxes": [[x1, y1, x2, y2], ...]} with integer coordinates in [0, 1000] (x left->right, y top->bottom).'
                if pm == "example_defined":
                    inst = f"Detect the EXACT target indicated by the red bounding box(es) in the Support Example(s) on the Query {mod} image. Return ONLY JSON: {{\"boxes\": [[x1, y1, x2, y2], ...]}}."
                else:
                    inst = f"Detect the {ep['human_name']} in the Query {mod} image" + (" using the red-boxed Support Example(s) as reference" if shot > 0 else "") + '. Return ONLY JSON: {"boxes": [[x1, y1, x2, y2], ...]}.'
                items = [(inst, None)]
                for s_i, s in enumerate(ep["support"], start=1):
                    s_mrec = manifest_indices[ds].get(s["sample_id"]) or manifest_indices[ds].get(s["case_id"])
                    s_rgb, s_msk, _ = cache.get_or_load(s, modality=mod, manifest_rec=s_mrec)
                    s_boxes = _mask_to_gt_boxes_norm(s_msk)
                    items.append((f"Support Example {s_i} (red boxes = {json.dumps(s_boxes[:5])}):", _draw_boxes_overlay(rgb_array_to_pil(s_rgb, max_side=args.max_side), s_boxes)))
                items.append(("Query Image -> Return JSON boxes:", q_pil))
                raw_txt = _gen_hf_vlm(mdl, proc, sys_p, items, max_new_tokens=256)
                pboxes, st = _parse_det_boxes(raw_txt)
                bm = _compute_box_metrics(pboxes, gt_mask)
                other_iou = None
                if cm == "target_switch" and ep.get("extra_meta", {}).get("other_mask_rule"):
                    oe = dict(q_entry, mask_rule=ep["extra_meta"]["other_mask_rule"])
                    _, ogt, _ = cache.get_or_load(oe, modality=mod, manifest_rec=q_mrec)
                    other_iou = _compute_box_metrics(pboxes, ogt)["union_box_iou"]
                ok = True
                rec_extra = {
                    "target_id": ep["target_id"], "control_mode": cm, "prompt_mode": pm, "shot": shot,
                    "parse_status": st, "pred_boxes": pboxes, "metrics": bm, "other_target_iou": other_iou,
                    "switch_box_gain": round(bm["union_box_iou"] - other_iou, 2) if other_iou is not None else None,
                    "raw_preview": raw_txt[:200],
                }

            elif args.task == "task4_neg_safety":
                shot = int(ep["shot"])
                support_raw, support_pils = [], []
                for s in ep["support"]:
                    s_mrec = manifest_indices[ds].get(s["sample_id"]) or manifest_indices[ds].get(s["case_id"])
                    s_rgb, s_msk, _ = cache.get_or_load(s, modality=mod, manifest_rec=s_mrec)
                    support_raw.append((s_rgb, s_msk))
                    support_pils.append((rgb_array_to_pil(s_rgb, max_side=args.max_side), mask_bool_to_bw_pil(s_msk, max_side=args.max_side)))

                if args.model == "universeg":
                    pred_mask, pinfo = _run_universeg(loaded, support_raw, q_rgb, qh, qw, device)
                elif args.model == "seggpt":
                    pred_mask, pinfo = _run_seggpt(loaded, support_raw, q_rgb, qh, qw, device)
                else:
                    mdl, proc = loaded
                    sys_p = build_vlm_system_prompt()
                    inst = build_vlm_task_instruction(mod, ep["human_name"], shot, "named", "standard")
                    items = [(inst, None)]
                    for s_i, (si, sm) in enumerate(support_pils, start=1):
                        items.append((f"Support Example {s_i} - Image:", si))
                        items.append((f"Support Example {s_i} - Mask:", sm))
                    items.append(("Query Image:", q_pil))
                    raw_txt = _gen_hf_vlm(mdl, proc, sys_p, items, max_new_tokens=1024)
                    pred_mask, pinfo = parse_vlm_contour_response(raw_txt, qh, qw)
                ok = True
                fp_area_pct = 100.0 * float(pred_mask.sum()) / float(qh * qw)
                rec_extra = {
                    "target_id": ep["target_id"], "shot": shot, "parse_status": pinfo.get("status", "ok"),
                    "rejected_correctly": int(fp_area_pct < 0.05), "fp_area_pct": round(fp_area_pct, 4),
                    "pred_empty": bool(not pred_mask.any()),
                }
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            rec_extra["parse_status"] = "runtime_error"

        rec = {
            "episode_id": ep_id, "task": args.task, "model": args.model, "modality": mod,
            "dataset": ds, "case_id": q_entry["case_id"], "patient_id": q_entry["patient_id"],
            "api_ok": ok, "cost_usd": 0.0, "latency_sec": round(time.time() - t0, 3),
            "error": err_msg, **rec_extra,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if idx == 1 or idx % 25 == 0 or idx == len(pending) or not ok:
            print(f"  [{args.task}|{args.model}] {idx}/{len(pending)} | ok={ok} | {rec['latency_sec']:.2f}s | {err_msg[:80]}", flush=True)


if __name__ == "__main__":
    main()

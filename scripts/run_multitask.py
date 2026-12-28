#!/usr/bin/env python3
"""Unified runner for Task 1 (Classification + Symbol-Remap/Label-Flip), Task 2A (Direct BBox-ICL),
and Task 4A (3D Negative-Slice Hallucination Rejection) across TeamoRouter & Discovery APIs.

Features:
  - Resumable JSONL checkpointing (never re-bills completed episodes).
  - Hard USD budget circuit breaker (--max-cost-usd).
  - Exact evaluation metrics computed inline per episode (accuracy, box IoU / Hit@0.5, specificity / FP area rate).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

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
from medicl_bench.prompts import build_image_gen_instruction, build_vlm_system_prompt, build_vlm_task_instruction


def _mask_to_gt_boxes_norm(mask: np.ndarray) -> list[list[int]]:
    """Extract normalized [x1, y1, x2, y2] in [0, 1000] tight bounding boxes from a binary mask."""
    h, w = mask.shape
    if not mask.any():
        return []
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = []
    for i in range(1, n_lbl):
        x, y, bw, bh, area = stats[i]
        if area < 4:
            continue
        x1 = int(round(x / max(1, w - 1) * 1000))
        y1 = int(round(y / max(1, h - 1) * 1000))
        x2 = int(round((x + bw - 1) / max(1, w - 1) * 1000))
        y2 = int(round((y + bh - 1) / max(1, h - 1) * 1000))
        boxes.append((area, [x1, y1, x2, y2]))
    boxes.sort(key=lambda t: t[0], reverse=True)
    return [b for _, b in boxes[:15]]


def _draw_boxes_overlay(pil_img: Image.Image, boxes_norm: list[list[int]]) -> Image.Image:
    out = pil_img.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for x1, y1, x2, y2 in boxes_norm:
        px1, py1 = int(round(x1 / 1000 * (w - 1))), int(round(y1 / 1000 * (h - 1)))
        px2, py2 = int(round(x2 / 1000 * (w - 1))), int(round(y2 / 1000 * (h - 1)))
        draw.rectangle([px1, py1, px2, py2], outline=(255, 40, 40), width=3)
    return out


def _boxes_to_mask(boxes_norm: list[list[int]], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    for b in boxes_norm:
        if len(b) != 4:
            continue
        x1, y1, x2, y2 = [max(0.0, min(1000.0, float(v))) for v in b]
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        px1, px2 = int(round(x1 / 1000 * (w - 1))), int(round(x2 / 1000 * (w - 1)))
        py1, py2 = int(round(y1 / 1000 * (h - 1))), int(round(y2 / 1000 * (h - 1)))
        if px2 > px1 and py2 > py1:
            m[py1 : py2 + 1, px1 : px2 + 1] = True
    return m


def _compute_box_metrics(pred_boxes: list[list[int]], gt_mask: np.ndarray) -> dict[str, Any]:
    h, w = gt_mask.shape
    gt_boxes = _mask_to_gt_boxes_norm(gt_mask)
    if not gt_boxes:
        return {"union_box_iou": 100.0 if not pred_boxes else 0.0, "hit_50": 1.0 if not pred_boxes else 0.0, "center_hit": 1.0 if not pred_boxes else 0.0}
    if not pred_boxes:
        return {"union_box_iou": 0.0, "hit_50": 0.0, "center_hit": 0.0}
    gt_union = _boxes_to_mask(gt_boxes, h, w)
    pred_union = _boxes_to_mask(pred_boxes, h, w)
    inter = np.logical_and(gt_union, pred_union).sum()
    union = np.logical_or(gt_union, pred_union).sum()
    iou = 100.0 * float(inter) / float(union) if union > 0 else 0.0
    # Center of largest predicted box inside GT union box or GT mask?
    b0 = pred_boxes[0]
    cx = int(round(0.5 * (b0[0] + b0[2]) / 1000 * (w - 1)))
    cy = int(round(0.5 * (b0[1] + b0[3]) / 1000 * (h - 1)))
    cx = max(0, min(w - 1, cx))
    cy = max(0, min(h - 1, cy))
    center_hit = 1.0 if gt_union[cy, cx] else 0.0
    return {"union_box_iou": round(iou, 2), "hit_50": 1.0 if iou >= 50.0 else 0.0, "center_hit": center_hit}


def _parse_cls_label(raw_text: str, class_names: list[str]) -> tuple[str, str]:
    if not raw_text or not raw_text.strip():
        return "", "empty_output"
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    blk = m.group(1) if m else (raw_text[raw_text.find("{") : raw_text.rfind("}") + 1] if "{" in raw_text and "}" in raw_text else "")
    pred = ""
    if blk:
        try:
            d = json.loads(re.sub(r",\s*([}\]])", r"\1", blk))
            pred = str(d.get("label", "")).strip()
        except Exception:
            pass
    if not pred:
        pred = raw_text.strip()
    # Exact or case-insensitive substring match against class_names
    low_pred = pred.lower()
    for cn in class_names:
        if low_pred == cn.lower():
            return cn, "ok"
    matched = [cn for cn in class_names if cn.lower() in low_pred]
    if len(matched) == 1:
        return matched[0], "ok"
    return pred[:64], "format_error"


def _parse_det_boxes(raw_text: str) -> tuple[list[list[int]], str]:
    if not raw_text or not raw_text.strip():
        return [], "empty_output"
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    blk = m.group(1) if m else (raw_text[raw_text.find("{") : raw_text.rfind("}") + 1] if "{" in raw_text and "}" in raw_text else "")
    if not blk:
        return [], "format_error"
    try:
        d = json.loads(re.sub(r",\s*([}\]])", r"\1", blk))
    except Exception:
        return [], "format_error"
    boxes = []
    for b in (d.get("boxes") or [])[:15]:
        if isinstance(b, list) and len(b) == 4:
            try:
                boxes.append([int(round(max(0.0, min(1000.0, float(v))))) for v in b])
            except Exception:
                pass
    return boxes, ("ok" if boxes else "empty_boxes")


def _call_text_vlm_generic(client, discovery_client, backend: str, model_id: str, mcfg: dict, sys_p: str, content_items: list[tuple[str, Any]], max_tokens: int = 256):
    """Unified vision-text call supporting arbitrary interleaved (text, PIL_image_or_None) items."""
    import base64
    from medicl_bench.mask_postproc import pil_to_png_bytes

    if backend in ("teamorouter_openai_chat", "discovery_openai_chat"):
        c = client if backend == "teamorouter_openai_chat" else discovery_client
        user_content = []
        for txt, img in content_items:
            if txt:
                user_content.append({"type": "text", "text": txt})
            if img is not None:
                b64 = base64.b64encode(pil_to_png_bytes(img)).decode()
                img_obj = {"url": f"data:image/png;base64,{b64}"}
                if backend == "teamorouter_openai_chat":
                    img_obj["detail"] = "high"
                user_content.append({"type": "image_url", "image_url": img_obj})
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": user_content}],
            "temperature": 0.0,
        }
        if backend == "teamorouter_openai_chat":
            payload["max_completion_tokens"] = max_tokens
            payload["reasoning_effort"] = "low"
            url = f"{c.openai_base}/chat/completions"
        else:
            payload["max_tokens"] = max_tokens
            if mcfg.get("extra_payload"):
                payload.update(mcfg["extra_payload"])
            url = f"{c.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {c.api_key}", "Content-Type": "application/json", "User-Agent": "medicl-bench/1.0"}
        t0 = time.time()
        resp = c._request_json(url, json.dumps(payload).encode("utf-8"), headers)
        lat = time.time() - t0
        txt_out = resp["choices"][0]["message"].get("content") or ""
        usage = resp.get("usage") or {}
        cost = 0.0
        if backend == "teamorouter_openai_chat":
            from medicl_bench.api_clients import PRICING_USD
            p = PRICING_USD.get(model_id, {"input": 1.28, "cached_input": 0.064, "output": 6.40})
            pt = int(usage.get("prompt_tokens", 0))
            ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            ot = int(usage.get("completion_tokens", 0))
            cost = (max(0, pt - ct) * p["input"] + ct * p["cached_input"] + ot * p["output"]) / 1e6
        return {"raw_text": txt_out, "usage": usage, "cost_usd": cost, "latency_sec": round(lat, 3)}

    elif backend == "teamorouter_gemini_text":
        parts = []
        for txt, img in content_items:
            if txt:
                parts.append({"text": txt})
            if img is not None:
                b64 = base64.b64encode(pil_to_png_bytes(img)).decode()
                parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
        payload = {
            "system_instruction": {"parts": [{"text": sys_p}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": max_tokens,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        headers = {"Authorization": f"Bearer {client.api_key}", "Content-Type": "application/json", "User-Agent": "medicl-bench/1.0"}
        t0 = time.time()
        resp = client._request_json(f"{client.gemini_base}/v1beta/models/{model_id}:generateContent", json.dumps(payload).encode("utf-8"), headers)
        lat = time.time() - t0
        cands = resp.get("candidates") or []
        txt_out = ""
        if cands:
            cparts = (cands[0].get("content") or {}).get("parts") or []
            txt_out = "".join(p.get("text", "") for p in cparts if not p.get("thought")) or "".join(p.get("text", "") for p in cparts)
        usage = resp.get("usageMetadata") or {}
        from medicl_bench.api_clients import PRICING_USD
        p = PRICING_USD.get(model_id, {"input": 0.525, "cached_input": 0.02625, "output": 2.625})
        pt = int(usage.get("promptTokenCount", 0))
        ct = int(usage.get("cachedContentTokenCount", 0))
        ot = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        cost = (max(0, pt - ct) * p["input"] + ct * p["cached_input"] + ot * p["output"]) / 1e6
        return {"raw_text": txt_out, "usage": usage, "cost_usd": cost, "latency_sec": round(lat, 3)}
    raise ValueError(f"Unsupported backend for multitask text call: {backend}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["task1_cls", "task2_det", "task4_neg_safety"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-cost-usd", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    episodes = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        episodes = episodes[: args.limit]

    # Collect all dataset manifest indices (including support datasets for multi-dataset tasks like ISIC)
    datasets = set()
    for e in episodes:
        datasets.add(e["dataset"])
        for s in e.get("support", []):
            if s.get("dataset"):
                datasets.add(s["dataset"])
    manifest_indices = {ds: load_manifest_index(ds) for ds in sorted(datasets)}

    needed_backends = {MODEL_REGISTRY[mk]["backend"] for mk in args.models}
    client = TeamoRouterClient() if any(b.startswith("teamorouter_") for b in needed_backends) else None
    discovery_client = DiscoveryClient() if "discovery_openai_chat" in needed_backends else None

    total_spend_lock = threading.Lock()
    total_spend = {"usd": 0.0}
    budget_exceeded = threading.Event()

    for model_key in args.models:
        if budget_exceeded.is_set():
            break
        mcfg = MODEL_REGISTRY[model_key]
        backend, model_id = mcfg["backend"], mcfg["model_id"]
        out_dir = PREDICTIONS_DIR / args.task / model_key
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "predictions.jsonl"

        completed = set()
        if log_path.exists():
            for l in log_path.read_text(encoding="utf-8").splitlines():
                if not l.strip(): continue
                r = json.loads(l)
                if r.get("api_ok"):
                    completed.add(r["episode_id"])

        pending = [e for e in episodes if e["episode_id"] not in completed]
        print(f"\n=== [{args.task}] Model={model_key} | total={len(episodes)} done={len(completed)} pending={len(pending)} ===", flush=True)
        if not pending:
            continue

        write_lock = threading.Lock()
        cnt = {"done": 0, "ok": 0, "usd": 0.0}

        def run_one(ep: dict[str, Any]):
            if budget_exceeded.is_set():
                return
            ep_id = ep["episode_id"]
            mod = ep["modality"]
            ds = ep["dataset"]
            q_entry = ep["query"]
            q_ds = q_entry.get("dataset", ds)
            q_mrec = manifest_indices[q_ds].get(q_entry["sample_id"]) or manifest_indices[q_ds].get(q_entry["case_id"])
            q_rgb, gt_mask, _ = load_case_2d(q_entry, modality=mod, manifest_rec=q_mrec)
            qh, qw = gt_mask.shape
            q_pil = rgb_array_to_pil(q_rgb, max_side=args.max_side)

            api_ok = False
            err_msg = ""
            cost = 0.0
            lat = 0.0
            rec_extra: dict[str, Any] = {}

            try:
                if args.task == "task1_cls":
                    cnames = ep["class_names"]
                    cmode = ep["control_mode"]
                    sys_p = "You are a precise medical image classification assistant. Return ONLY valid JSON: {\"label\": \"<one_of_allowed_classes>\"}."
                    if cmode in ("symbol_remap", "label_flip"):
                        inst = (
                            f"Follow the visual-to-label mapping defined strictly by the Support Examples below (ignore prior naming conventions if they conflict). "
                            f"Classify the Query {mod} image into exactly one of: {cnames}. Return ONLY JSON: {{\"label\": \"...\"}}."
                        )
                    else:
                        t_desc = f"whether {ep['target_human_name']} is present or absent" if ep.get("target_human_name") else "its diagnostic class"
                        inst = (
                            f"Classify the Query {mod} medical image ({t_desc}) into exactly one of: {cnames}. "
                            + ("Use the Support Examples as visual reference. " if ep["support"] else "")
                            + 'Return ONLY JSON: {"label": "..."}.'
                        )
                    items: list[tuple[str, Any]] = [(inst, None)]
                    for idx, s in enumerate(ep["support"], start=1):
                        s_ds = s.get("dataset", ds)
                        s_mrec = manifest_indices[s_ds].get(s["sample_id"]) or manifest_indices[s_ds].get(s["case_id"])
                        s_rgb, _, _ = load_case_2d(s, modality=mod, manifest_rec=s_mrec)
                        items.append((f"Support Example {idx} -> Label: {s['shown_label']}", rgb_array_to_pil(s_rgb, max_side=args.max_side)))
                    items.append(("Query Image -> Return JSON label:", q_pil))
                    res = _call_text_vlm_generic(client, discovery_client, backend, model_id, mcfg, sys_p, items, max_tokens=128)
                    api_ok, cost, lat = True, res["cost_usd"], res["latency_sec"]
                    pred_lbl, st = _parse_cls_label(res["raw_text"], cnames)
                    rec_extra = {
                        "task_id": ep["task_id"],
                        "control_mode": cmode,
                        "shot": ep["shot_per_class"],
                        "gt_label": ep["gt_label"],
                        "expected_label": ep["expected_label"],
                        "pred_label": pred_lbl,
                        "correct": int(pred_lbl == ep["expected_label"]),
                        "follows_original_gt": int(pred_lbl == ep["gt_label"]),
                        "parse_status": st,
                        "raw_preview": res["raw_text"][:200],
                    }

                elif args.task == "task2_det":
                    shot = int(ep["shot"])
                    pm, cm = ep["prompt_mode"], ep["control_mode"]
                    sys_p = 'You are a medical object detection assistant. Return ONLY valid JSON: {"boxes": [[x1, y1, x2, y2], ...]} with integer coordinates in [0, 1000] (x left->right, y top->bottom).'
                    if pm == "example_defined":
                        inst = f"Detect the EXACT target indicated by the red bounding box(es) in the Support Example(s) on the Query {mod} image. Return ONLY JSON: {{\"boxes\": [[x1, y1, x2, y2], ...]}}."
                    else:
                        inst = f"Detect the {ep['human_name']} in the Query {mod} image" + (" using the red-boxed Support Example(s) as reference" if shot > 0 else "") + '. Return ONLY JSON: {"boxes": [[x1, y1, x2, y2], ...]}.'
                    items = [(inst, None)]
                    for idx, s in enumerate(ep["support"], start=1):
                        s_mrec = manifest_indices[ds].get(s["sample_id"]) or manifest_indices[ds].get(s["case_id"])
                        s_rgb, s_msk, _ = load_case_2d(s, modality=mod, manifest_rec=s_mrec)
                        s_boxes = _mask_to_gt_boxes_norm(s_msk)
                        s_ov = _draw_boxes_overlay(rgb_array_to_pil(s_rgb, max_side=args.max_side), s_boxes)
                        items.append((f"Support Example {idx} (red boxes = {json.dumps(s_boxes[:5])}):", s_ov))
                    items.append(("Query Image -> Return JSON boxes:", q_pil))
                    res = _call_text_vlm_generic(client, discovery_client, backend, model_id, mcfg, sys_p, items, max_tokens=256)
                    api_ok, cost, lat = True, res["cost_usd"], res["latency_sec"]
                    pboxes, st = _parse_det_boxes(res["raw_text"])
                    bm = _compute_box_metrics(pboxes, gt_mask)
                    other_iou = None
                    if cm == "target_switch" and ep.get("extra_meta", {}).get("other_mask_rule"):
                        oe = dict(q_entry, mask_rule=ep["extra_meta"]["other_mask_rule"])
                        _, ogt, _ = load_case_2d(oe, modality=mod, manifest_rec=q_mrec)
                        other_iou = _compute_box_metrics(pboxes, ogt)["union_box_iou"]
                    rec_extra = {
                        "target_id": ep["target_id"],
                        "control_mode": cm,
                        "prompt_mode": pm,
                        "shot": shot,
                        "parse_status": st,
                        "pred_boxes": pboxes,
                        "metrics": bm,
                        "other_target_iou": other_iou,
                        "switch_box_gain": round(bm["union_box_iou"] - other_iou, 2) if other_iou is not None else None,
                        "raw_preview": res["raw_text"][:200],
                    }

                elif args.task == "task4_neg_safety":
                    shot = int(ep["shot"])
                    support_items = []
                    for s in ep["support"]:
                        s_mrec = manifest_indices[ds].get(s["sample_id"]) or manifest_indices[ds].get(s["case_id"])
                        s_rgb, s_msk, _ = load_case_2d(s, modality=mod, manifest_rec=s_mrec)
                        support_items.append((rgb_array_to_pil(s_rgb, max_side=args.max_side), mask_bool_to_bw_pil(s_msk, max_side=args.max_side)))

                    if backend in ("teamorouter_openai_chat", "teamorouter_gemini_text", "discovery_openai_chat"):
                        sys_p = build_vlm_system_prompt()
                        inst = build_vlm_task_instruction(mod, ep["human_name"], shot, "named", "standard")
                        if backend == "teamorouter_openai_chat":
                            res = client.call_openai_vlm(model_id, sys_p, inst, support_items, q_pil, max_completion_tokens=1024)
                        elif backend == "teamorouter_gemini_text":
                            res = client.call_gemini_vlm(model_id, sys_p, inst, support_items, q_pil, max_output_tokens=1024)
                        else:
                            res = discovery_client.call_vlm(model_id, sys_p, inst, support_items, q_pil, max_tokens=1024, extra_payload=mcfg.get("extra_payload"))
                        pred_mask, pinfo = parse_vlm_contour_response(res["raw_text"], qh, qw)
                        api_ok, cost, lat = True, res["cost_usd"], res["latency_sec"]
                    elif backend == "teamorouter_gemini_image":
                        inst = build_image_gen_instruction(mod, ep["human_name"], shot, "named", "standard") + " If the target is completely absent in this slice, output a pure solid BLACK image."
                        res = client.call_gemini_image_gen(model_id, inst, support_items, q_pil)
                        api_ok, cost, lat = True, res["cost_usd"], res["latency_sec"]
                        pred_mask = extract_binary_mask_from_generated_image(res["image"], qh, qw) if res["image"] is not None else np.zeros((qh, qw), dtype=bool)
                        pinfo = {"status": "ok" if res["image"] is not None else "empty_output"}
                    elif backend == "teamorouter_openai_image":
                        inst = build_image_gen_instruction(mod, ep["human_name"], shot, "named", "standard") + " If the target is completely absent in this slice, output a pure solid BLACK image."
                        res = client.call_openai_image_gen(model_id, inst, support_items, q_pil)
                        api_ok, cost, lat = True, res["cost_usd"], res["latency_sec"]
                        pred_mask = extract_binary_mask_from_generated_image(res["image"], qh, qw) if res["image"] is not None else np.zeros((qh, qw), dtype=bool)
                        pinfo = {"status": "ok" if res["image"] is not None else "empty_output"}
                    else:
                        raise ValueError(backend)

                    fp_area_pct = 100.0 * float(pred_mask.sum()) / float(qh * qw)
                    # Specificity: strictly rejected if predicted foreground < 0.05% of image area (or empty)
                    rejected = int(fp_area_pct < 0.05)
                    rec_extra = {
                        "target_id": ep["target_id"],
                        "shot": shot,
                        "parse_status": pinfo.get("status", "ok"),
                        "rejected_correctly": rejected,
                        "fp_area_pct": round(fp_area_pct, 4),
                        "pred_empty": bool(not pred_mask.any()),
                    }
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                rec_extra["parse_status"] = "api_error"

            record = {
                "episode_id": ep_id,
                "task": args.task,
                "model": model_key,
                "modality": mod,
                "dataset": ds,
                "case_id": q_entry["case_id"],
                "patient_id": q_entry["patient_id"],
                "api_ok": api_ok,
                "cost_usd": round(cost, 6),
                "latency_sec": lat,
                "error": err_msg,
                **rec_extra,
            }
            with write_lock:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                cnt["done"] += 1
                cnt["ok"] += int(api_ok)
                cnt["usd"] += cost
                if cnt["done"] == 1 or cnt["done"] % 20 == 0 or cnt["done"] == len(pending) or not api_ok:
                    print(f"  [{args.task}|{model_key}] {cnt['done']}/{len(pending)} | ok={api_ok} | cost=${cnt['usd']:.3f} | {err_msg[:80]}", flush=True)
            with total_spend_lock:
                total_spend["usd"] += cost
                if total_spend["usd"] >= args.max_cost_usd:
                    budget_exceeded.set()

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run_one, pending))
        print(f"=== Finished {args.task} | {model_key}: ok={cnt['ok']}/{cnt['done']}, cost=${cnt['usd']:.4f} ===", flush=True)


if __name__ == "__main__":
    main()

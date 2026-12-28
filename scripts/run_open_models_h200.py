#!/usr/bin/env python3
"""H200 GPU runner for open-weight models in MedICL-Bench.

Supports:
  - universeg            (JJGO/UniverSeg, native 128x128 grayscale ICL medical segmentation)
  - seggpt               (BAAI/SegGPT ViT-L visual in-context segmentation)
  - qwen3-vl-8b          (Qwen/Qwen3-VL-8B-Instruct, multi-polygon JSON contour protocol)
  - qwen3-vl-32b         (Qwen/Qwen3-VL-32B-Instruct, multi-polygon JSON contour protocol)
  - medgemma-2-e4b       (google/medgemma-2-E4B-it, multi-polygon JSON contour protocol)
  - qwen-image-edit-2511 (Qwen/Qwen-Image-Edit-2511, multi-reference mask synthesis)
  - qwen3-vl-8b-sam2.1   (Qwen3-VL-8B box/point predictor + frozen SAM2.1-hiera-large)

All models write the exact same predictions.jsonl + masks/<episode_id>.png schema
as run_api_benchmark.py so evaluate_predictions.py evaluates all 10+1 models uniformly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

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

SAM_PROMPT_SPEC = (
    "Return ONLY a single valid JSON object (no prose) specifying prompts for SAM2 segmentation:\n"
    '{"boxes": [[x1, y1, x2, y2], ...], "points": [{"x": x, "y": y, "label": 1}, ...]}\n'
    "Rules:\n"
    "- Coordinates are integers in [0, 1000] (x left->right, y top->bottom).\n"
    "- Up to 5 tight bounding boxes around the target instance(s) and up to 5 foreground points (label=1) / background points (label=0).\n"
    '- If the target is absent, return {"boxes": [], "points": []}.'
)


def _load_completed(log_paths: list[Path]) -> set[str]:
    done = set()
    for lp in log_paths:
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("api_ok"):
                        done.add(rec["episode_id"])
                except Exception:
                    continue
    return done


class Case2DLRUCache:
    """Bounded RAM cache for decoded 2D (rgb, mask, spacing) slices to avoid re-reading 3D NIfTIs."""
    def __init__(self, maxsize: int = 512):
        self.maxsize = maxsize
        self._d: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, Any]] = OrderedDict()

    def get_or_load(self, entry: dict[str, Any], modality: str, manifest_rec: Any):
        key = (
            entry.get("dataset"),
            entry.get("sample_id"),
            entry.get("case_id"),
            entry.get("slice_idx"),
            entry.get("mask_rule"),
            modality,
        )
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key]
        val = load_case_2d(entry, modality=modality, manifest_rec=manifest_rec)
        self._d[key] = val
        if len(self._d) > self.maxsize:
            self._d.popitem(last=False)
        return val


def _parse_sam_prompts(raw_text: str, h: int, w: int) -> tuple[list[list[float]], list[list[float]], list[int], str]:
    if not raw_text or not raw_text.strip():
        return [], [], [], "empty_output"
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    blk = m.group(1) if m else (raw_text[raw_text.find("{") : raw_text.rfind("}") + 1] if "{" in raw_text and "}" in raw_text else "")
    if not blk:
        return [], [], [], "format_error"
    try:
        d = json.loads(re.sub(r",\s*([}\]])", r"\1", blk))
    except Exception:
        return [], [], [], "format_error"
    boxes, pts, labels = [], [], []
    for b in (d.get("boxes") or [])[:5]:
        if isinstance(b, list) and len(b) == 4:
            try:
                x1, y1, x2, y2 = [max(0.0, min(1000.0, float(v))) for v in b]
                boxes.append([x1 / 1000 * (w - 1), y1 / 1000 * (h - 1), x2 / 1000 * (w - 1), y2 / 1000 * (h - 1)])
            except Exception:
                pass
    for p in (d.get("points") or [])[:5]:
        if isinstance(p, dict) and "x" in p and "y" in p:
            try:
                px = max(0.0, min(1000.0, float(p["x"]))) / 1000 * (w - 1)
                py = max(0.0, min(1000.0, float(p["y"]))) / 1000 * (h - 1)
                pl = 1 if int(p.get("label", 1)) == 1 else 0
                pts.append([px, py])
                labels.append(pl)
            except Exception:
                pass
    if not boxes and not pts:
        return [], [], [], "empty_mask"
    return boxes, pts, labels, "ok"


def _run_universeg(model, support_raw, q_rgb, qh, qw, device):
    """Native UniverSeg 128x128 single-channel inference."""
    if not support_raw:
        return np.zeros((qh, qw), dtype=bool), {"status": "not_applicable_0shot"}

    def to_gray_128(arr: np.ndarray, is_mask: bool = False) -> torch.Tensor:
        if arr.ndim == 3:
            pil = Image.fromarray(arr.astype(np.uint8)).convert("L")
        else:
            pil = Image.fromarray((arr.astype(np.uint8) * 255) if is_mask else arr.astype(np.uint8), mode="L")
        pil = pil.resize((128, 128), resample=Image.NEAREST if is_mask else Image.BILINEAR)
        t = torch.from_numpy(np.asarray(pil, dtype=np.float32)) / 255.0
        if is_mask:
            t = (t >= 0.5).float()
        return t.unsqueeze(0)  # (1, 128, 128)

    s_imgs = torch.stack([to_gray_128(si, False) for si, _ in support_raw], dim=0).unsqueeze(0).to(device)  # (1, S, 1, 128, 128)
    s_lbls = torch.stack([to_gray_128(sm, True) for _, sm in support_raw], dim=0).unsqueeze(0).to(device)
    q_img = to_gray_128(q_rgb, False).unsqueeze(0).to(device)  # (1, 1, 128, 128)

    with torch.no_grad():
        logits = model(q_img, s_imgs, s_lbls)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()

    prob_pil = Image.fromarray((np.clip(probs, 0, 1) * 255).astype(np.uint8), mode="L")
    prob_full = np.asarray(prob_pil.resize((qw, qh), resample=Image.BILINEAR), dtype=np.uint8)
    pred = prob_full >= 128
    return pred, {"status": "ok" if pred.any() else "empty_mask", "native_res": 128}


def _run_seggpt(seggpt_bundle, support_raw, q_rgb, qh, qw, device):
    """Native SegGPT multi-support inference (binary class mask: 0=background, 1=foreground)."""
    if not support_raw:
        return np.zeros((qh, qw), dtype=bool), {"status": "not_applicable_0shot"}
    model, image_processor = seggpt_bundle

    q_pil = Image.fromarray(q_rgb.astype(np.uint8), mode="RGB")
    prompt_imgs = [Image.fromarray(si.astype(np.uint8), mode="RGB") for si, _ in support_raw]
    # HuggingFace SegGptImageProcessor expects 2D class-id prompt masks (0=bg, 1=fg) with num_labels=1 (binary + bg)
    prompt_masks = [
        Image.fromarray(sm.astype(np.uint8), mode="L")
        for _, sm in support_raw
    ]

    prob_accum = np.zeros((qh, qw), dtype=np.float32)
    with torch.no_grad():
        for p_img, p_msk in zip(prompt_imgs, prompt_masks):
            inputs = image_processor(
                images=q_pil,
                prompt_images=p_img,
                prompt_masks=p_msk,
                num_labels=1,
                return_tensors="pt",
            ).to(device)
            outputs = model(**inputs)
            pred_map = image_processor.post_process_semantic_segmentation(outputs, target_sizes=[(qh, qw)])[0]
            pred_np = (pred_map.cpu().numpy() > 0).astype(np.float32)
            prob_accum += pred_np
    prob_mean = prob_accum / len(prompt_imgs)
    pred = prob_mean >= 0.5
    return pred, {"status": "ok" if pred.any() else "empty_mask"}


def _build_support_collage(
    support_pils: list[tuple[Optional[Image.Image], Image.Image]],
    cell_size: int = 256,
    max_side: int = 512,
) -> tuple[Image.Image, str]:
    """Deterministic support-pair collage for multi-reference image-editing models (max 2 input images: [collage, query]).

    Layout: K rows x 2 cols (left=Support Image, right=Support Mask) with 4px neutral divider,
    or K rows x 1 col for mask_only control. Scaled proportionally to fit max_side.
    """
    k = len(support_pils)
    pad = 4
    mask_only = all(si is None for si, _ in support_pils)
    cols = 1 if mask_only else 2
    w = cols * cell_size + (cols - 1) * pad
    h = k * cell_size + (k - 1) * pad
    canvas = Image.new("RGB", (w, h), color=(128, 128, 128))
    for r, (si, sm) in enumerate(support_pils):
        y = r * (cell_size + pad)
        if mask_only:
            canvas.paste(sm.convert("RGB").resize((cell_size, cell_size), Image.NEAREST), (0, y))
        else:
            canvas.paste(si.convert("RGB").resize((cell_size, cell_size), Image.BICUBIC), (0, y))
            canvas.paste(sm.convert("RGB").resize((cell_size, cell_size), Image.NEAREST), (cell_size + pad, y))
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        canvas = canvas.resize((max(16, int(round(w * scale))), max(16, int(round(h * scale)))), Image.BICUBIC)
    layout = f"{k}x{cols}_cell{cell_size}_out{canvas.width}x{canvas.height}"
    return canvas, layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True, choices=[
        "universeg", "seggpt", "qwen3-vl-8b", "qwen3-vl-32b", "medgemma-2-e4b", "qwen-image-edit-2511", "qwen3-vl-8b-sam2.1"
    ])
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model-path", default="", help="Optional local HF/checkpoint path override")
    ap.add_argument("--sam2-path", default="", help="Optional local SAM2.1 checkpoint path for qwen3-vl-8b-sam2.1")
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shots", default="", help="Optional comma-separated shot filter, e.g. 1,3,5")
    ap.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for multi-GPU parallelism")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards")
    ap.add_argument("--extra-resume-logs", nargs="*", default=[], help="Extra predictions.jsonl files whose completed episode_ids can be skipped")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mcfg = MODEL_REGISTRY[args.model]
    model_id = args.model_path or mcfg["model_id"]

    episodes = [
        json.loads(line)
        for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.shots:
        allowed_shots = {int(s.strip()) for s in args.shots.split(",") if s.strip()}
        episodes = [e for e in episodes if int(e["shot"]) in allowed_shots]
    # Sort by (dataset, target_id, case_id, shot) for maximum LRU cache locality!
    episodes.sort(key=lambda e: (e["dataset"], e["target_id"], e["query"]["case_id"], int(e["shot"]), int(e["fold"])))
    if args.num_shards > 1:
        # Group by query case_id so all shots of a case land on the same shard for cache hits
        case_keys = sorted({(e["dataset"], e["target_id"], e["query"]["case_id"]) for e in episodes})
        my_cases = {ck for i, ck in enumerate(case_keys) if i % args.num_shards == args.shard_idx}
        episodes = [e for e in episodes if (e["dataset"], e["target_id"], e["query"]["case_id"]) in my_cases]
    if args.limit > 0:
        episodes = episodes[: args.limit]

    out_dir = PREDICTIONS_DIR / args.run_name / args.model
    mask_dir = out_dir / "masks"
    raw_img_dir = out_dir / "raw_images"
    mask_dir.mkdir(parents=True, exist_ok=True)
    if args.model == "qwen-image-edit-2511":
        raw_img_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / (f"predictions_shard{args.shard_idx}of{args.num_shards}.jsonl" if args.num_shards > 1 else "predictions.jsonl")
    resume_paths = [out_dir / "predictions.jsonl", log_path] + [Path(p) for p in args.extra_resume_logs]
    completed = _load_completed(resume_paths)
    pending = [e for e in episodes if e["episode_id"] not in completed]
    print(f"[{args.model}] shard={args.shard_idx}/{args.num_shards} device={device} model_id={model_id} total={len(episodes)} done={len(completed)} pending={len(pending)}", flush=True)
    if not pending:
        return

    datasets = sorted({e["dataset"] for e in pending})
    manifest_indices = {ds: load_manifest_index(ds) for ds in datasets}
    case_cache = Case2DLRUCache(maxsize=512)

    # Load requested model cleanly
    loaded: Any = None
    sam2_predictor: Any = None

    if args.model == "universeg":
        u_dir = Path(args.model_path) if args.model_path else (ROOT_DIR / "models/UniverSeg")
        sys.path.insert(0, str(u_dir))
        from universeg import universeg
        mdl = universeg(pretrained=False)
        ckpt = u_dir / "universeg_v1_nf64_ss64_STA.pt"
        state = torch.load(str(ckpt), map_location="cpu")
        mdl.load_state_dict(state, strict=True)
        loaded = mdl.to(device).eval()

    elif args.model == "seggpt":
        from transformers import SegGptImageProcessor, SegGptForImageSegmentation
        proc = SegGptImageProcessor.from_pretrained(model_id, local_files_only=True)
        mdl = SegGptForImageSegmentation.from_pretrained(model_id, local_files_only=True).to(device).eval()
        loaded = (mdl, proc)

    elif args.model in ("qwen3-vl-8b", "qwen3-vl-32b", "qwen3-vl-8b-sam2.1"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        q_path = args.model_path or MODEL_REGISTRY["qwen3-vl-8b" if args.model == "qwen3-vl-8b-sam2.1" else args.model]["model_id"]
        proc = AutoProcessor.from_pretrained(q_path, local_files_only=True)
        mdl = Qwen3VLForConditionalGeneration.from_pretrained(
            q_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to(device).eval()
        loaded = (mdl, proc)
        if args.model == "qwen3-vl-8b-sam2.1":
            from transformers import Sam2Model, Sam2Processor
            s_id = args.sam2_path or str(ROOT_DIR / "models/sam2.1-hiera-large")
            sam2_predictor = (
                Sam2Model.from_pretrained(s_id, local_files_only=True).to(device).eval(),
                Sam2Processor.from_pretrained(s_id, local_files_only=True),
            )

    elif args.model == "medgemma-2-e4b":
        from transformers import AutoProcessor, AutoModelForImageTextToText
        proc = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        mdl = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, local_files_only=True
        ).to(device).eval()
        loaded = (mdl, proc)

    elif args.model == "qwen-image-edit-2511":
        from diffusers import QwenImageEditPlusPipeline
        pipe = QwenImageEditPlusPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=True)
        pipe.to(device)
        loaded = pipe

    for idx, ep in enumerate(pending, start=1):
        ep_id = ep["episode_id"]
        ds = ep["dataset"]
        mod = ep["modality"]
        shot = int(ep["shot"])
        prompt_mode = ep["prompt_mode"]
        control_mode = ep["control_mode"]
        q_entry = ep["query"]
        m_idx = manifest_indices[ds]

        q_mrec = m_idx.get(q_entry["sample_id"]) or m_idx.get(q_entry["case_id"])
        q_rgb, gt_mask, spacing_yx = case_cache.get_or_load(q_entry, modality=mod, manifest_rec=q_mrec)
        qh, qw = gt_mask.shape
        q_pil = rgb_array_to_pil(q_rgb, max_side=args.max_side)

        support_raw = []
        support_pils = []
        for s_entry in ep["support"]:
            s_mrec = m_idx.get(s_entry["sample_id"]) or m_idx.get(s_entry["case_id"])
            s_rgb, s_mask, _ = case_cache.get_or_load(s_entry, modality=mod, manifest_rec=s_mrec)
            s_rgb_eff = np.zeros_like(s_rgb) if control_mode == "mask_only" else s_rgb
            support_raw.append((s_rgb_eff, s_mask))
            s_img_pil = None if control_mode == "mask_only" else rgb_array_to_pil(s_rgb, max_side=args.max_side)
            s_mask_pil = mask_bool_to_bw_pil(s_mask, max_side=args.max_side)
            support_pils.append((s_img_pil, s_mask_pil))

        if control_mode == "shuffled_pair" and len(support_raw) > 1:
            support_raw = [(support_raw[i][0], support_raw[(i + 1) % len(support_raw)][1]) for i in range(len(support_raw))]
            support_pils = [(support_pils[i][0], support_pils[(i + 1) % len(support_pils)][1]) for i in range(len(support_pils))]

        t0 = time.time()
        ok = False
        err_msg = ""
        parse_info: dict[str, Any] = {}
        pred_mask = np.zeros((qh, qw), dtype=bool)

        try:
            if args.model == "universeg":
                pred_mask, parse_info = _run_universeg(loaded, support_raw, q_rgb, qh, qw, device)
                ok = True
            elif args.model == "seggpt":
                pred_mask, parse_info = _run_seggpt(loaded, support_raw, q_rgb, qh, qw, device)
                ok = True
            elif args.model in ("qwen3-vl-8b", "qwen3-vl-32b", "medgemma-2-e4b", "qwen3-vl-8b-sam2.1"):
                mdl, proc = loaded
                sys_p = build_vlm_system_prompt()
                if args.model == "qwen3-vl-8b-sam2.1":
                    base_inst = build_vlm_task_instruction(mod, ep["human_name"], shot, prompt_mode, control_mode).split("Return ONLY")[0]
                    inst = base_inst + "\n" + SAM_PROMPT_SPEC
                else:
                    inst = build_vlm_task_instruction(mod, ep["human_name"], shot, prompt_mode, control_mode)

                content: list[dict[str, Any]] = [{"type": "text", "text": inst}]
                images_ordered: list[Image.Image] = []
                for s_idx, (si, sm) in enumerate(support_pils, start=1):
                    if si is not None:
                        content.append({"type": "text", "text": f"Support Example {s_idx} - Image:"})
                        content.append({"type": "image", "image": si})
                        images_ordered.append(si)
                    content.append({"type": "text", "text": f"Support Example {s_idx} - Mask:"})
                    content.append({"type": "image", "image": sm})
                    images_ordered.append(sm)
                content.append({"type": "text", "text": "Query Image:"})
                content.append({"type": "image", "image": q_pil})
                images_ordered.append(q_pil)

                messages = [
                    {"role": "system", "content": [{"type": "text", "text": sys_p}]},
                    {"role": "user", "content": content},
                ]
                prompt_text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = proc(text=[prompt_text], images=images_ordered, return_tensors="pt", padding=True).to(mdl.device)
                with torch.no_grad():
                    gen_ids = mdl.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, repetition_penalty=1.05)
                new_ids = gen_ids[:, inputs["input_ids"].shape[1] :]
                raw_text = proc.batch_decode(new_ids, skip_special_tokens=True)[0]
                ok = True

                if args.model == "qwen3-vl-8b-sam2.1":
                    boxes, pts, plbls, st = _parse_sam_prompts(raw_text, qh, qw)
                    parse_info = {"status": st, "n_boxes": len(boxes), "n_points": len(pts), "raw_text_preview": raw_text[:300]}
                    if st == "ok":
                        sam2_mdl, sam2_proc = sam2_predictor
                        q_full_pil = Image.fromarray(q_rgb.astype(np.uint8), mode="RGB")
                        merged = np.zeros((qh, qw), dtype=bool)
                        with torch.no_grad():
                            if boxes:
                                for b in boxes:
                                    s_in = sam2_proc(images=q_full_pil, input_boxes=[[b]], return_tensors="pt").to(device)
                                    s_out = sam2_mdl(**s_in, multimask_output=True)
                                    pmasks = sam2_proc.post_process_masks(
                                        s_out.pred_masks.cpu(), s_in["original_sizes"]
                                    )[0]  # (num_obj, num_masks, H, W)
                                    best = int(torch.argmax(s_out.iou_scores[0, 0]).item())
                                    merged |= (pmasks[0, best].numpy() > 0.5)
                            elif pts:
                                s_in = sam2_proc(
                                    images=q_full_pil,
                                    input_points=[[pts]],
                                    input_labels=[[plbls]],
                                    return_tensors="pt",
                                ).to(device)
                                s_out = sam2_mdl(**s_in, multimask_output=True)
                                pmasks = sam2_proc.post_process_masks(
                                    s_out.pred_masks.cpu(), s_in["original_sizes"]
                                )[0]
                                best = int(torch.argmax(s_out.iou_scores[0, 0]).item())
                                merged |= (pmasks[0, best].numpy() > 0.5)
                        pred_mask = merged
                else:
                    pred_mask, parse_info = parse_vlm_contour_response(raw_text, qh, qw)
                    parse_info["raw_text_preview"] = raw_text[:300]

            elif args.model == "qwen-image-edit-2511":
                inst = build_image_gen_instruction(mod, ep["human_name"], shot, prompt_mode, control_mode)
                collage_layout = "none_0shot"
                if support_pils:
                    collage_img, collage_layout = _build_support_collage(support_pils, cell_size=256, max_side=512)
                    if control_mode == "mask_only":
                        inst = (
                            "Image 1 is a vertical stack of example binary segmentation masks (white=target, black=background). "
                            "Image 2 is the Query Medical Image. "
                            + inst
                        )
                    else:
                        inst = (
                            "Image 1 is a grid of support examples: each row shows [Left: Support Medical Image | Right: Binary Ground Truth Mask (white=target, black=background)]. "
                            "Image 2 is the Query Medical Image to segment. "
                            + inst
                        )
                    ref_imgs = [collage_img, q_pil]
                else:
                    ref_imgs = [q_pil]
                gen = torch.Generator(device=device).manual_seed(42)
                with torch.no_grad():
                    out = loaded(
                        image=ref_imgs,
                        prompt=inst,
                        negative_prompt=" ",
                        height=512,
                        width=512,
                        num_inference_steps=20,
                        true_cfg_scale=4.0,
                        generator=gen,
                    )
                gen_img = out.images[0].convert("RGB")
                gen_img.save(raw_img_dir / f"{ep_id}.png")
                pred_mask = extract_binary_mask_from_generated_image(gen_img, qh, qw)
                parse_info = {
                    "status": "ok" if pred_mask.any() else "empty_mask",
                    "gen_size": list(gen_img.size),
                    "collage_layout": collage_layout,
                }
                ok = True

        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            parse_info = {"status": "runtime_error", "error": err_msg}

        latency = time.time() - t0
        mask_path = mask_dir / f"{ep_id}.png"
        Image.fromarray((pred_mask.astype(np.uint8)) * 255, mode="L").save(mask_path)
        metrics = compute_binary_metrics(pred_mask, gt_mask, spacing_yx=spacing_yx)

        other_dice = None
        if control_mode == "target_switch" and ep.get("extra_meta", {}).get("other_mask_rule"):
            other_entry = dict(q_entry, mask_rule=ep["extra_meta"]["other_mask_rule"])
            _, other_gt, _ = load_case_2d(other_entry, modality=mod, manifest_rec=q_mrec)
            other_dice = round(compute_binary_metrics(pred_mask, other_gt, spacing_yx=spacing_yx)["dice"], 4)

        rec = {
            "episode_id": ep_id,
            "model": args.model,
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
            "api_ok": ok,
            "parse_status": parse_info.get("status", "unknown"),
            "parse_info": parse_info,
            "metrics": metrics,
            "other_target_dice": other_dice,
            "switch_net_gain": round(metrics["dice"] - other_dice, 4) if other_dice is not None else None,
            "cost_usd": 0.0,
            "latency_sec": round(latency, 3),
            "error": err_msg,
            "mask_path": str(mask_path),
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if idx == 1 or idx % 20 == 0 or idx == len(pending) or not ok:
            print(
                f"  [{args.model} s{args.shard_idx}/{args.num_shards}] {idx}/{len(pending)} | ep={ep_id} | status={rec['parse_status']} | dice={metrics['dice']:.1f}% | {latency:.2f}s"
                + (f" ERR={err_msg[:120]}" if err_msg else ""),
                flush=True,
            )


if __name__ == "__main__":
    main()

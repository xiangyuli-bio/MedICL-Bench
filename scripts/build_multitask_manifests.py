#!/usr/bin/env python3
"""Build strictly patient-disjoint multi-task Medical Visual ICL manifests:

1. task1_cls.jsonl (Image-Level Classification & Grading + Symbol-Remap / Label-Flip Controls):
   - Dermoscopy (ISIC 2017, 3-class: benign_nevus / melanoma / seborrheic_keratosis)
   - Pathology (GlaS, 2-class: benign / malignant from official Grade.csv, strictly patient-disjoint)
   - 3D CT / MR / PET Slice-Level Target Presence (present / absent from real empty-GT vs valid slices)

2. task2_det.jsonl (Object-Level Medical Localization / Detection, Direct BBox-ICL):
   - All 10 modalities (11 DEV_TARGET_IDS x 4 patients x 0/1/3/5-shot) + Target-Switch Box (4 pairs)

3. task4_neg_safety.jsonl (Clinical Safety: 3D Negative-Slice Hallucination Rejection):
   - Empty-GT slices from CT (word_liver), MR (flare_organ_liver, msd_brain_tumor_whole_tumor), PET (flare_organ_pet_liver)
   - Given K=1,3 positive support examples, model must output empty mask (Specificity & Hallucination Area Rate).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medicl_bench.config import ROOT_DIR, BENCH_MANIFEST_DIR, DEV_TARGET_IDS, TARGET_SWITCH_PAIRS
from medicl_bench.data_io import eval_mask_rule, load_manifest_index, resolve_local_file


def _find_negative_slice(entry: dict[str, Any], mrec: dict[str, Any]) -> int | None:
    """Find a deterministic anatomically central negative (empty-GT) slice in a 3D NIfTI volume."""
    lbl_path = resolve_local_file(entry["label_path"])
    lbl = np.asarray(nib.load(str(lbl_path)).dataobj)
    if lbl.ndim == 3:
        lbl_zyx = np.transpose(lbl, (2, 1, 0))
    else:
        return None
    z_dim = lbl_zyx.shape[0]
    mask = eval_mask_rule(lbl_zyx, entry["mask_rule"])
    fg_per_z = mask.reshape(z_dim, -1).sum(axis=1)
    # Exclude extreme top/bottom 10% empty air slices; pick central negative slice near valid region
    lo, hi = max(1, int(0.15 * z_dim)), min(z_dim - 1, int(0.85 * z_dim))
    neg_zs = [z for z in range(lo, hi) if fg_per_z[z] == 0]
    if not neg_zs:
        neg_zs = [z for z in range(z_dim) if fg_per_z[z] == 0]
    if not neg_zs:
        return None
    return int(neg_zs[len(neg_zs) // 2])


def build_task1_cls(pools: dict[str, Any]) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1A. Dermoscopy: ISIC 2017 3-Class (benign_nevus / melanoma / seborrheic_keratosis)
    # ------------------------------------------------------------------
    isic_classes = [
        ("isic2017_bn_benign_nevus", "benign_nevus"),
        ("isic2017_mel_melanoma", "melanoma"),
        ("isic2017_sk_seborrheic_keratosis", "seborrheic_keratosis"),
    ]
    isic_sup: dict[str, list[dict]] = {}
    isic_qry: list[tuple[dict, str]] = []
    for tid, cname in isic_classes:
        p = pools[tid]
        ds_name = p["dataset"]
        isic_sup[cname] = [dict(s, dataset=ds_name, class_label=cname) for s in p["support_pool"][:3]]
        # Pick 10 evenly spaced query patients
        qp = p["query_pool"]
        idxs = [int(round(i * (len(qp) - 1) / 9)) for i in range(10)]
        for i in idxs:
            isic_qry.append((dict(qp[i], dataset=ds_name, class_label=cname), cname))

    cls_names = ["benign_nevus", "melanoma", "seborrheic_keratosis"]
    remap_map = {"benign_nevus": "Class_A", "melanoma": "Class_B", "seborrheic_keratosis": "Class_C"}
    flip_map = {"benign_nevus": "melanoma", "melanoma": "seborrheic_keratosis", "seborrheic_keratosis": "benign_nevus"}

    for q_item, gt_lbl in isic_qry:
        for shot_per_cls in [0, 1, 3]:
            sup = []
            if shot_per_cls > 0:
                for k in range(shot_per_cls):
                    for cn in cls_names:
                        sup.append(dict(isic_sup[cn][k], shown_label=cn))
            eps.append({
                "episode_id": f"cls_isic2017__standard__s{shot_per_cls}__{q_item['dataset']}_{q_item['case_id']}",
                "task_id": "cls_isic2017",
                "modality": "Dermoscopy",
                "dataset": q_item["dataset"],
                "control_mode": "standard",
                "shot_per_class": shot_per_cls,
                "class_names": cls_names,
                "gt_label": gt_lbl,
                "expected_label": gt_lbl,
                "support": sup,
                "query": q_item,
            })
        # Symbol-Remap (1-shot per class: benign_nevus->Class_A, melanoma->Class_B, sk->Class_C)
        sup_rm = [dict(isic_sup[cn][0], shown_label=remap_map[cn]) for cn in cls_names]
        eps.append({
            "episode_id": f"cls_isic2017__symbol_remap__s1__{q_item['dataset']}_{q_item['case_id']}",
            "task_id": "cls_isic2017",
            "modality": "Dermoscopy",
            "dataset": q_item["dataset"],
            "control_mode": "symbol_remap",
            "shot_per_class": 1,
            "class_names": list(remap_map.values()),
            "gt_label": gt_lbl,
            "expected_label": remap_map[gt_lbl],
            "support": sup_rm,
            "query": q_item,
        })
        # Label-Flip (1-shot per class: cyclic shift!)
        sup_fl = [dict(isic_sup[cn][0], shown_label=flip_map[cn]) for cn in cls_names]
        eps.append({
            "episode_id": f"cls_isic2017__label_flip__s1__{q_item['dataset']}_{q_item['case_id']}",
            "task_id": "cls_isic2017",
            "modality": "Dermoscopy",
            "dataset": q_item["dataset"],
            "control_mode": "label_flip",
            "shot_per_class": 1,
            "class_names": cls_names,
            "gt_label": gt_lbl,
            "expected_label": flip_map[gt_lbl],
            "support": sup_fl,
            "query": q_item,
        })

    # ------------------------------------------------------------------
    # 1B. Pathology: GlaS 2-Class Grading (benign vs malignant from official Grade.csv, patient-disjoint!)
    # ------------------------------------------------------------------
    grade_csv = ROOT_DIR / "raw/glas/Warwick QU Dataset (Released 2016_07_08)/Grade.csv"
    grade_by_name = {}
    with open(grade_csv) as f:
        for row in csv.DictReader(f):
            vals = list(row.values())
            grade_by_name[vals[0].strip()] = vals[2].strip().lower()

    glas_pool = pools["glas_gland"]
    # Group all GlaS cases by patient_id and grade
    all_glas = glas_pool["support_pool"] + glas_pool["query_pool"]
    sup_pids = {s["patient_id"] for s in glas_pool["support_pool"]}
    # Ensure both benign and malignant exist in support pool; pick 3 benign & 3 malignant from 2+2 dedicated support patients
    by_grade_pid: dict[str, dict[str, list[dict]]] = {"benign": defaultdict(list), "malignant": defaultdict(list)}
    for item in all_glas:
        g = grade_by_name.get(item["case_id"])
        if g in by_grade_pid:
            by_grade_pid[g][item["patient_id"]].append(item)

    # Pick first 2 patients of each grade as support (disjoint from query patients!)
    g_sup_pids = set()
    glas_sup: dict[str, list[dict]] = {"benign": [], "malignant": []}
    for g in ["benign", "malignant"]:
        pids = sorted(by_grade_pid[g].keys())
        use_pids = pids[:2]
        g_sup_pids.update(use_pids)
        pool_items = [it for pid in use_pids for it in by_grade_pid[g][pid]]
        idxs = [int(round(i * (len(pool_items) - 1) / 2)) for i in range(3)]
        glas_sup[g] = [pool_items[i] for i in idxs]

    glas_qry: list[tuple[dict, str]] = []
    for g in ["benign", "malignant"]:
        q_items = [it for pid, items in sorted(by_grade_pid[g].items()) if pid not in g_sup_pids for it in items]
        idxs = [int(round(i * (len(q_items) - 1) / 9)) for i in range(10)]
        for i in idxs:
            glas_qry.append((q_items[i], g))

    g_names = ["benign", "malignant"]
    g_remap = {"benign": "Class_A", "malignant": "Class_B"}
    g_flip = {"benign": "malignant", "malignant": "benign"}

    for q_item, gt_lbl in glas_qry:
        for shot_per_cls in [0, 1, 3]:
            sup = []
            if shot_per_cls > 0:
                for k in range(shot_per_cls):
                    for cn in g_names:
                        sup.append(dict(glas_sup[cn][k], shown_label=cn))
            eps.append({
                "episode_id": f"cls_glas_grade__standard__s{shot_per_cls}__{q_item['case_id']}",
                "task_id": "cls_glas_grade",
                "modality": "Pathology",
                "dataset": "glas",
                "control_mode": "standard",
                "shot_per_class": shot_per_cls,
                "class_names": g_names,
                "gt_label": gt_lbl,
                "expected_label": gt_lbl,
                "support": sup,
                "query": q_item,
            })
        sup_rm = [dict(glas_sup[cn][0], shown_label=g_remap[cn]) for cn in g_names]
        eps.append({
            "episode_id": f"cls_glas_grade__symbol_remap__s1__{q_item['case_id']}",
            "task_id": "cls_glas_grade",
            "modality": "Pathology",
            "dataset": "glas",
            "control_mode": "symbol_remap",
            "shot_per_class": 1,
            "class_names": ["Class_A", "Class_B"],
            "gt_label": gt_lbl,
            "expected_label": g_remap[gt_lbl],
            "support": sup_rm,
            "query": q_item,
        })
        sup_fl = [dict(glas_sup[cn][0], shown_label=g_flip[cn]) for cn in g_names]
        eps.append({
            "episode_id": f"cls_glas_grade__label_flip__s1__{q_item['case_id']}",
            "task_id": "cls_glas_grade",
            "modality": "Pathology",
            "dataset": "glas",
            "control_mode": "label_flip",
            "shot_per_class": 1,
            "class_names": g_names,
            "gt_label": gt_lbl,
            "expected_label": g_flip[gt_lbl],
            "support": sup_fl,
            "query": q_item,
        })

    # ------------------------------------------------------------------
    # 1C. 3D CT / MR / PET Slice-Level Presence Classification (present vs absent)
    # ------------------------------------------------------------------
    pres_targets = [
        ("word_liver", "CT", "liver"),
        ("msd_brain_tumor_whole_tumor", "MR", "whole brain tumor"),
        ("flare_organ_pet_liver", "PET", "liver"),
    ]
    for tid, mod, hname in pres_targets:
        pool = pools[tid]
        m_idx = load_manifest_index(pool["dataset"])
        # Build 3 positive & 3 negative support slices from support_pool
        sup_pos, sup_neg = [], []
        for s in pool["support_pool"]:
            sup_pos.append(dict(s))
            nz = _find_negative_slice(s, m_idx.get(s["sample_id"]))
            if nz is not None:
                sup_neg.append(dict(s, slice_idx=nz))
        assert len(sup_pos) >= 3 and len(sup_neg) >= 3, f"Insufficient pos/neg supports for {tid}"

        # Pick 8 query patients -> 8 positive slices + 8 negative slices = 16 queries per modality
        qp = pool["query_pool"]
        idxs = [int(round(i * (len(qp) - 1) / 7)) for i in range(8)]
        q_pairs = []
        for i in idxs:
            q = qp[i]
            nz = _find_negative_slice(q, m_idx.get(q["sample_id"]))
            if nz is not None:
                q_pairs.append((dict(q), "present"))
                q_pairs.append((dict(q, slice_idx=nz), "absent"))

        p_names = ["present", "absent"]
        p_remap = {"present": "Class_A", "absent": "Class_B"}
        for q_item, gt_lbl in q_pairs:
            tag = f"{q_item['case_id']}_z{q_item['slice_idx']}"
            for shot_per_cls in [0, 1, 3]:
                sup = []
                if shot_per_cls > 0:
                    for k in range(shot_per_cls):
                        sup.append(dict(sup_pos[k], shown_label="present"))
                        sup.append(dict(sup_neg[k], shown_label="absent"))
                eps.append({
                    "episode_id": f"cls_pres_{tid}__standard__s{shot_per_cls}__{tag}",
                    "task_id": f"cls_pres_{tid}",
                    "modality": mod,
                    "dataset": pool["dataset"],
                    "target_human_name": hname,
                    "control_mode": "standard",
                    "shot_per_class": shot_per_cls,
                    "class_names": p_names,
                    "gt_label": gt_lbl,
                    "expected_label": gt_lbl,
                    "support": sup,
                    "query": q_item,
                })
            sup_rm = [dict(sup_pos[0], shown_label="Class_A"), dict(sup_neg[0], shown_label="Class_B")]
            eps.append({
                "episode_id": f"cls_pres_{tid}__symbol_remap__s1__{tag}",
                "task_id": f"cls_pres_{tid}",
                "modality": mod,
                "dataset": pool["dataset"],
                "target_human_name": hname,
                "control_mode": "symbol_remap",
                "shot_per_class": 1,
                "class_names": ["Class_A", "Class_B"],
                "gt_label": gt_lbl,
                "expected_label": p_remap[gt_lbl],
                "support": sup_rm,
                "query": q_item,
            })

    return eps


def build_task2_det() -> list[dict[str, Any]]:
    """Select 11 DEV_TARGET_IDS (all 10 modalities) x 3 patients x 0/1/3/5-shot + 4 switch pairs x 3 patients x 1-shot."""
    lean_main = [json.loads(l) for l in (BENCH_MANIFEST_DIR / "stage2_lean_151_4shots.jsonl").read_text().splitlines() if l.strip()]
    lean_ctrl = [json.loads(l) for l in (BENCH_MANIFEST_DIR / "stage2_lean_controls_226.jsonl").read_text().splitlines() if l.strip()]

    dev_set = set(DEV_TARGET_IDS)
    by_tid_cids = defaultdict(list)
    for e in lean_main:
        if e["target_id"] in dev_set and e["query"]["case_id"] not in by_tid_cids[e["target_id"]]:
            by_tid_cids[e["target_id"]].append(e["query"]["case_id"])
    keep_det = {(tid, cid) for tid, cids in by_tid_cids.items() for cid in cids[:3]}

    det_eps = []
    for e in lean_main:
        if (e["target_id"], e["query"]["case_id"]) in keep_det:
            d = dict(e)
            d["episode_id"] = "det__" + e["episode_id"]
            det_eps.append(d)

    # Add Target-Switch Box (all 5 pairs x 2 patients x 2 dirs x 1-shot = 20 eps)
    by_pair = defaultdict(list)
    for e in lean_ctrl:
        if e["control_mode"] == "target_switch" and int(e["shot"]) == 1:
            sp = e["extra_meta"]["switch_pair"]
            cid = e["query"]["case_id"]
            if cid not in by_pair[sp]:
                by_pair[sp].append(cid)
    keep_sw = {sp: set(cids[:2]) for sp, cids in by_pair.items()}
    for e in lean_ctrl:
        if e["control_mode"] == "target_switch" and int(e["shot"]) == 1:
            if e["query"]["case_id"] in keep_sw[e["extra_meta"]["switch_pair"]]:
                d = dict(e)
                d["episode_id"] = "det__" + e["episode_id"]
                det_eps.append(d)
    return det_eps


def build_task4_neg_safety(pools: dict[str, Any]) -> list[dict[str, Any]]:
    """Build 3D Negative-Slice Hallucination Rejection benchmark (4 targets x 8 negative patients x 1 & 3-shot = 64 eps)."""
    neg_targets = ["word_liver", "flare_organ_liver", "msd_brain_tumor_whole_tumor", "flare_organ_pet_liver"]
    eps = []
    for tid in neg_targets:
        pool = pools[tid]
        m_idx = load_manifest_index(pool["dataset"])
        sup5 = pool["support_pool"]
        qp = pool["query_pool"]
        idxs = [int(round(i * (len(qp) - 1) / 7)) for i in range(8)]
        for i in idxs:
            q = qp[i]
            nz = _find_negative_slice(q, m_idx.get(q["sample_id"]))
            if nz is None:
                continue
            q_neg = dict(q, slice_idx=nz)
            for shot in [1, 3]:
                eps.append({
                    "episode_id": f"negsafe__{tid}__s{shot}__{q['case_id']}_z{nz}",
                    "target_id": tid,
                    "modality": pool["modality"],
                    "dataset": pool["dataset"],
                    "raw_target": pool["raw_target"],
                    "human_name": pool["human_name"],
                    "shot": shot,
                    "fold": 0,
                    "prompt_mode": "named",
                    "control_mode": "negative_slice",
                    "support": sup5[:shot],
                    "query": q_neg,
                    "extra_meta": {"is_negative_gt": True},
                })
    return eps


def main():
    pools = json.loads((BENCH_MANIFEST_DIR / "all_43_target_pools.json").read_text(encoding="utf-8"))

    t1 = build_task1_cls(pools)
    t2 = build_task2_det()
    t4 = build_task4_neg_safety(pools)

    (BENCH_MANIFEST_DIR / "task1_cls.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in t1) + "\n")
    (BENCH_MANIFEST_DIR / "task2_det.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in t2) + "\n")
    (BENCH_MANIFEST_DIR / "task4_neg_safety.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in t4) + "\n")

    print(f"MULTITASK_MANIFESTS_OK:")
    print(f"  task1_cls.jsonl        : {len(t1)} eps (ISIC2017 3-cls + GlaS 2-cls + CT/MR/PET Presence + Symbol-Remap/Label-Flip)")
    print(f"  task2_det.jsonl        : {len(t2)} eps (10 modalities BBox-ICL 0/1/3/5-shot + Target-Switch Box)")
    print(f"  task4_neg_safety.jsonl : {len(t4)} eps (CT/MR/PET 3D Negative-Slice Hallucination Rejection 1/3-shot)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Convert GlaS (MICCAI 2015 Warwick-QU) into MedICL-Bench canonical format + patient-disjoint 0/1/3/5-shot episodes."""

import csv
import itertools
import json
import random
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(os.environ.get("MEDICL_BENCH_ROOT", Path(__file__).resolve().parent.parent))
RAW_DIR = ROOT / "raw" / "glas" / "Warwick QU Dataset (Released 2016_07_08)"
CANON_DIR = ROOT / "canonical"
EP_DIR = ROOT / "01episodes" / "pathology_seed42"

METADATA_COLUMNS = [
    "dataset_name",
    "patient_id",
    "patient_id_source",
    "case_id",
    "image_id",
    "volume_id",
    "raw_image_path",
    "raw_label_path",
    "canonical_image_path",
    "canonical_label_path",
    "modality",
    "dimension",
    "dimension_order",
    "channel_names",
    "image_format_raw",
    "label_format_raw",
    "image_format_canonical",
    "label_format_canonical",
    "raw_shape",
    "canonical_shape",
    "spacing",
    "orientation",
    "affine_available",
    "label_dtype",
    "raw_label_values",
    "canonical_label_values",
    "conversion_status",
    "quality_flags",
    "error_message",
]


def compute_bbox(mask_bool: np.ndarray):
    ys, xs = np.where(mask_bool)
    if len(ys) == 0:
        return []
    return [int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())]


def main():
    img_out_dir = CANON_DIR / "images" / "glas"
    lbl_out_dir = CANON_DIR / "labels" / "glas"
    inst_out_dir = CANON_DIR / "instance_labels" / "glas"
    manifest_dir = CANON_DIR / "manifests"
    meta_dir = CANON_DIR / "metadata"
    for d in [img_out_dir, lbl_out_dir, inst_out_dir, manifest_dir, meta_dir, EP_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    with open(RAW_DIR / "Grade.csv", "r", encoding="utf-8") as f:
        grade_rows = list(csv.DictReader(f))

    assert len(grade_rows) == 165, f"Expected 165 GlaS images, got {len(grade_rows)}"

    manifest_records = []
    meta_rows = []

    for row in grade_rows:
        case_id = row["name"].strip()
        patient_num = int(row["patient ID"].strip())
        patient_id = f"patient_{patient_num:02d}"
        grade_glas = row[" grade (GlaS)"].strip()
        grade_detail = row[" grade (Sirinukunwattana et al. 2015)"].strip()

        if case_id.startswith("train_"):
            official_split = "train"
        elif case_id.startswith("testA_"):
            official_split = "testA"
        elif case_id.startswith("testB_"):
            official_split = "testB"
        else:
            official_split = "unknown"

        raw_img_path = RAW_DIR / f"{case_id}.bmp"
        raw_lbl_path = RAW_DIR / f"{case_id}_anno.bmp"
        assert raw_img_path.exists(), f"Missing image: {raw_img_path}"
        assert raw_lbl_path.exists(), f"Missing mask: {raw_lbl_path}"

        img_pil = Image.open(raw_img_path).convert("RGB")
        img_arr = np.asarray(img_pil, dtype=np.uint8)
        h, w, c = img_arr.shape

        inst_arr = np.asarray(Image.open(raw_lbl_path))
        if inst_arr.ndim == 3:
            inst_arr = inst_arr[:, :, 0]
        raw_unique = [int(v) for v in np.unique(inst_arr)]
        num_instances = len([v for v in raw_unique if v > 0])
        bin_mask = (inst_arr > 0).astype(np.uint8)
        inst_u16 = inst_arr.astype(np.uint16)

        canon_img_rel = f"canonical/images/glas/{case_id}.tif"
        canon_lbl_rel = f"canonical/labels/glas/{case_id}.tif"
        canon_inst_rel = f"canonical/instance_labels/glas/{case_id}.tif"

        Image.fromarray(img_arr).save(img_out_dir / f"{case_id}.tif", compression="tiff_deflate")
        Image.fromarray(bin_mask, mode="L").save(lbl_out_dir / f"{case_id}.tif", compression="tiff_deflate")
        Image.fromarray(inst_u16).save(inst_out_dir / f"{case_id}.tif", compression="tiff_deflate")

        fg_pixels = int(bin_mask.sum())
        fg_ratio = float(fg_pixels / (h * w))
        bbox = compute_bbox(bin_mask > 0)

        meta_row = {
            "dataset_name": "glas",
            "patient_id": patient_id,
            "patient_id_source": "warwick_grade_csv_patient_id",
            "case_id": case_id,
            "image_id": case_id,
            "volume_id": case_id,
            "raw_image_path": str(raw_img_path),
            "raw_label_path": str(raw_lbl_path),
            "canonical_image_path": canon_img_rel,
            "canonical_label_path": canon_lbl_rel,
            "modality": "pathology",
            "dimension": "2D",
            "dimension_order": "HWC/HW",
            "channel_names": None,
            "image_format_raw": "bmp",
            "label_format_raw": "bmp",
            "image_format_canonical": "tif",
            "label_format_canonical": "tif",
            "raw_shape": [h, w, c],
            "canonical_shape": [h, w, c],
            "spacing": None,
            "orientation": None,
            "affine_available": False,
            "label_dtype": "uint8",
            "raw_label_values": raw_unique,
            "canonical_label_values": [0, 1],
            "conversion_status": "ok",
            "quality_flags": "",
            "error_message": "",
        }

        record = {
            "sample_id": f"glas_{case_id}",
            "dataset": "glas",
            "modality": "pathology",
            "dimension": "2D",
            "patient_id": patient_id,
            "patient_id_source": "warwick_grade_csv_patient_id",
            "case_id": case_id,
            "image_id": case_id,
            "volume_id": case_id,
            "original_case_id": case_id,
            "official_split": official_split,
            "grade_glas": grade_glas,
            "grade_detail": grade_detail,
            "num_instances": num_instances,
            "instance_label_path": canon_inst_rel,
            "image_paths": {"default": canon_img_rel},
            "label_path": canon_lbl_rel,
            "shape_hw": [h, w],
            "spacing": None,
            "orientation": None,
            "dimension_order": "HWC/HW",
            "affine_available": False,
            "tasks": {
                "gland": {
                    "label_rule": "label == 1",
                    "valid_slices": [],
                    "bbox": bbox,
                    "foreground_stats": {
                        "foreground_pixels": fg_pixels,
                        "foreground_ratio": fg_ratio,
                    },
                    "quality_flags": [],
                    "exclude_from_eval": False,
                }
            },
            "raw_provenance": {
                "raw_image_path": str(raw_img_path),
                "raw_label_path": str(raw_lbl_path),
                "canonical_image_path": canon_img_rel,
                "canonical_label_path": canon_lbl_rel,
            },
            "metadata_row": meta_row,
        }
        manifest_records.append(record)
        meta_rows.append(meta_row)

    manifest_records.sort(key=lambda r: (r["patient_id"], r["case_id"]))
    meta_rows.sort(key=lambda r: (r["patient_id"], r["case_id"]))

    manifest_path = manifest_dir / "glas.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in manifest_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta_csv_path = meta_dir / "glas.csv"
    with open(meta_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        for row in meta_rows:
            csv_row = {
                k: ("" if v is None else (json.dumps(v) if isinstance(v, list) else v))
                for k, v in row.items()
            }
            writer.writerow(csv_row)

    # Patient-grouped split:
    # 5 support-pool patients (2 benign: patient_13, patient_15; 3 malignant: patient_06, patient_08, patient_16)
    # All 5 patients have official training FOVs; ALL FOVs of these 5 patients are excluded from query set.
    # Remaining 11 patients (152 FOVs: 68 benign + 84 malignant) form the strictly patient-disjoint query set.
    support_patient_ids = ["patient_06", "patient_08", "patient_13", "patient_15", "patient_16"]
    support_patient_set = set(support_patient_ids)

    rng = random.Random(42)
    support_pool = []
    for pid in support_patient_ids:
        # Prefer official train FOVs with non-empty foreground
        cands = [
            r for r in manifest_records
            if r["patient_id"] == pid
            and r["official_split"] == "train"
            and r["tasks"]["gland"]["foreground_stats"]["foreground_pixels"] > 0
        ]
        cands.sort(key=lambda r: r["case_id"])
        assert len(cands) > 0, f"No valid train candidate for {pid}"
        support_pool.append(rng.choice(cands))

    query_list = [
        r for r in manifest_records
        if r["patient_id"] not in support_patient_set
    ]
    query_list.sort(key=lambda r: (r["patient_id"], r["case_id"]))

    # Strict patient disjointness check
    sup_pids_set = {r["patient_id"] for r in support_pool}
    qry_pids_set = {r["patient_id"] for r in query_list}
    assert len(sup_pids_set & qry_pids_set) == 0, "Patient overlap between support and query!"
    assert len(sup_pids_set) == 5
    assert len(qry_pids_set) == 11

    def make_entry(rec, is_support=False):
        e = {
            "patient_id": rec["patient_id"],
            "case_id": rec["case_id"],
            "sample_id": rec["sample_id"],
            "image_path": rec["image_paths"]["default"],
            "label_path": rec["label_path"],
            "mask_rule": "label == 1",
            "valid_slices": [],
            "slice_idx": None,
        }
        if is_support:
            e["selected_support_slices"] = []
        return e

    support_pool_pids = [r["patient_id"] for r in support_pool]
    query_case_ids = [r["case_id"] for r in query_list]
    query_unique_pids = sorted(qry_pids_set)

    ep_dir = EP_DIR / "glas_gland"
    ep_dir.mkdir(parents=True, exist_ok=True)
    ep_summary = {}
    for shot in [0, 1, 3, 5]:
        combos = [()] if shot == 0 else list(itertools.combinations(support_pool, shot))
        out_file = ep_dir / f"glas_gland_{shot}shot_seed42.jsonl"
        n_eps = 0
        with open(out_file, "w", encoding="utf-8") as f:
            for fold_idx, sup_combo in enumerate(combos):
                sup_entries = [make_entry(r, is_support=True) for r in sup_combo]
                sup_pids = [r["patient_id"] for r in sup_combo]
                for q_rec in query_list:
                    ep = {
                        "episode_id": f"glas_gland_fold{fold_idx}_seed42_{q_rec['case_id']}",
                        "dataset": "glas",
                        "task": "gland",
                        "target_label_rule": "label == 1",
                        "support": sup_entries,
                        "query": make_entry(q_rec, is_support=False),
                        "metadata": {
                            "fold": fold_idx,
                            "seed": 42,
                            "shot": shot,
                            "support_pool_size": len(support_pool),
                            "support_pool_patient_ids": support_pool_pids,
                            "support_patient_ids": sup_pids,
                            "query_patient_ids": query_unique_pids,
                            "query_case_ids": query_case_ids,
                            "query_exclusion_patient_ids": support_pool_pids,
                            "query_pool_size_full": len(query_list),
                            "query_num_requested": None,
                            "query_num_effective": len(query_list),
                            "query_num_truncated": False,
                            "query_sort_policy": "pid_case_lex",
                            "query_exclusion_scope": "patient_grouped_support_pool_excluded",
                            "support_subset_policy": "patient_disjoint_grade_balanced_seed42",
                            "support_mode": "patient_shot",
                            "slice_selection_policy": "none_2d",
                            "support_slice_indices": {pid: [] for pid in sup_pids},
                            "patient_disjoint_verified": True,
                            "warnings": [],
                        },
                    }
                    f.write(json.dumps(ep, ensure_ascii=False) + "\n")
                    n_eps += 1
        ep_summary[f"{shot}shot"] = {"folds": len(combos), "episodes": n_eps, "file": str(out_file)}

    benign_q = sum(1 for r in query_list if r["grade_glas"] == "benign")
    malig_q = sum(1 for r in query_list if r["grade_glas"] == "malignant")

    split_info = {
        "dataset": "glas",
        "source": "Warwick QU Dataset (Released 2016_07_08) via Project-MONAI mirror",
        "split_protocol": "patient_grouped_disjoint (using official Grade.csv patient ID)",
        "counts": {
            "total_canonical_images": len(manifest_records),
            "total_patients": 16,
            "support_pool_patients": 5,
            "support_pool_excluded_fovs": len(manifest_records) - len(query_list),
            "query_patients": 11,
            "query_images": len(query_list),
            "query_benign": benign_q,
            "query_malignant": malig_q,
        },
        "patient_overlap_support_query": 0,
        "support_pool_5": [
            {
                "case_id": r["case_id"],
                "patient_id": r["patient_id"],
                "grade_glas": r["grade_glas"],
                "official_split": r["official_split"],
            }
            for r in support_pool
        ],
        "episodes": ep_summary,
    }
    with open(meta_dir / "glas_split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    print("GlaS conversion complete!")
    print(json.dumps(split_info["counts"], indent=2))
    print("Support pool (5):", [f"{x['case_id']}({x['patient_id']},{x['grade_glas']})" for x in split_info["support_pool_5"]])
    print("Episodes:", {k: (v["folds"], v["episodes"]) for k, v in ep_summary.items()})


if __name__ == "__main__":
    main()

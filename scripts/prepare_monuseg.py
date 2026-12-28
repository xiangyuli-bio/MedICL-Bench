#!/usr/bin/env python3
"""Convert MoNuSeg 2018 (from RationAI/MoNuSeg parquet) into MedICL-Bench canonical format + 0/1/3/5-shot episodes."""

import csv
import io
import itertools
import json
import os
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(os.environ.get("MEDICL_BENCH_ROOT", Path(__file__).resolve().parent.parent))
RAW_DIR = ROOT / "raw" / "monuseg"
CANON_DIR = ROOT / "canonical"
EP_DIR = ROOT / "01episodes" / "pathology_seed42"

TISSUE_NAMES = {
    0: "Unknown",
    1: "Breast",
    2: "Kidney",
    3: "Liver",
    4: "Prostate",
    5: "Bladder",
    6: "Colon",
    7: "Stomach",
}

# Official 30 MoNuSeg 2018 training cases (from Kumar et al., TMI 2017 / MICCAI 2018)
OFFICIAL_2018_TRAIN_30 = {
    "TCGA-A7-A13E-01Z-00-DX1",
    "TCGA-A7-A13F-01Z-00-DX1",
    "TCGA-AR-A1AK-01Z-00-DX1",
    "TCGA-AR-A1AS-01Z-00-DX1",
    "TCGA-E2-A1B5-01Z-00-DX1",
    "TCGA-E2-A14V-01Z-00-DX1",
    "TCGA-B0-5711-01Z-00-DX1",
    "TCGA-HE-7128-01Z-00-DX1",
    "TCGA-HE-7129-01Z-00-DX1",
    "TCGA-HE-7130-01Z-00-DX1",
    "TCGA-B0-5710-01Z-00-DX1",
    "TCGA-B0-5698-01Z-00-DX1",
    "TCGA-18-5592-01Z-00-DX1",
    "TCGA-38-6178-01Z-00-DX1",
    "TCGA-49-4488-01Z-00-DX1",
    "TCGA-50-5931-01Z-00-DX1",
    "TCGA-21-5784-01Z-00-DX1",
    "TCGA-21-5786-01Z-00-DX1",
    "TCGA-G9-6336-01Z-00-DX1",
    "TCGA-G9-6348-01Z-00-DX1",
    "TCGA-G9-6356-01Z-00-DX1",
    "TCGA-G9-6363-01Z-00-DX1",
    "TCGA-CH-5767-01Z-00-DX1",
    "TCGA-G9-6362-01Z-00-DX1",
    "TCGA-DK-A2I6-01A-01-TS1",
    "TCGA-G2-A2EK-01A-02-TSB",
    "TCGA-AY-A8YK-01A-01-TS1",
    "TCGA-NH-A8F7-01A-01-TS1",
    "TCGA-KB-A93J-01A-01-TS1",
    "TCGA-RD-A8N9-01A-01-TS1",
}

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
    img_out_dir = CANON_DIR / "images" / "monuseg"
    lbl_out_dir = CANON_DIR / "labels" / "monuseg"
    inst_out_dir = CANON_DIR / "instance_labels" / "monuseg"
    manifest_dir = CANON_DIR / "manifests"
    meta_dir = CANON_DIR / "metadata"
    for d in [img_out_dir, lbl_out_dir, inst_out_dir, manifest_dir, meta_dir, EP_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    manifest_records = []
    meta_rows = []
    split_records = {"train_official_30": [], "test_official_14": [], "train_extended_2020_excluded_7": []}

    for split_name in ["train", "test"]:
        pq_path = RAW_DIR / f"{split_name}.parquet"
        pf = pq.ParquetFile(pq_path)
        table = pf.read()
        num_rows = table.num_rows
        for idx in range(num_rows):
            patient = table["patient"][idx].as_py()
            tissue_id = int(table["tissue"][idx].as_py())
            tissue_name = TISSUE_NAMES.get(tissue_id, "Unknown")

            if split_name == "train" and patient not in OFFICIAL_2018_TRAIN_30:
                split_records["train_extended_2020_excluded_7"].append(
                    {"patient_id": patient, "tissue": tissue_name}
                )
                continue

            img_bytes = table["image"][idx].as_py()["bytes"]
            img_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img_arr = np.asarray(img_pil, dtype=np.uint8)
            h, w, c = img_arr.shape

            inst_list = table["instances"][idx].as_py()
            bin_mask = np.zeros((h, w), dtype=np.uint8)
            inst_mask = np.zeros((h, w), dtype=np.uint16)
            for inst_idx, inst_entry in enumerate(inst_list, start=1):
                m = np.asarray(Image.open(io.BytesIO(inst_entry["bytes"])), dtype=bool)
                bin_mask[m] = 1
                inst_mask[m] = inst_idx

            case_id = patient
            # TCGA patient ID is the first 12 chars (e.g. TCGA-38-6178), unique per slide here
            tcga_patient = "-".join(patient.split("-")[:3])

            canon_img_rel = f"canonical/images/monuseg/{case_id}.tif"
            canon_lbl_rel = f"canonical/labels/monuseg/{case_id}.tif"
            canon_inst_rel = f"canonical/instance_labels/monuseg/{case_id}.tif"

            Image.fromarray(img_arr).save(img_out_dir / f"{case_id}.tif", compression="tiff_deflate")
            Image.fromarray(bin_mask, mode="L").save(lbl_out_dir / f"{case_id}.tif", compression="tiff_deflate")
            Image.fromarray(inst_mask).save(inst_out_dir / f"{case_id}.tif", compression="tiff_deflate")

            fg_pixels = int(bin_mask.sum())
            fg_ratio = float(fg_pixels / (h * w))
            bbox = compute_bbox(bin_mask > 0)
            raw_ref = f"hf://RationAI/MoNuSeg/{split_name}.parquet#{idx}"

            meta_row = {
                "dataset_name": "monuseg",
                "patient_id": tcga_patient,
                "patient_id_source": "tcga_patient_barcode",
                "case_id": case_id,
                "image_id": case_id,
                "volume_id": case_id,
                "raw_image_path": raw_ref,
                "raw_label_path": raw_ref,
                "canonical_image_path": canon_img_rel,
                "canonical_label_path": canon_lbl_rel,
                "modality": "pathology",
                "dimension": "2D",
                "dimension_order": "HWC/HW",
                "channel_names": None,
                "image_format_raw": "parquet_rgb",
                "label_format_raw": "xml_instances_parquet",
                "image_format_canonical": "tif",
                "label_format_canonical": "tif",
                "raw_shape": [h, w, c],
                "canonical_shape": [h, w, c],
                "spacing": None,
                "orientation": None,
                "affine_available": False,
                "label_dtype": "uint8",
                "raw_label_values": [0, 1],
                "canonical_label_values": [0, 1],
                "conversion_status": "ok",
                "quality_flags": "",
                "error_message": "",
            }

            record = {
                "sample_id": f"monuseg_{case_id}",
                "dataset": "monuseg",
                "modality": "pathology",
                "dimension": "2D",
                "patient_id": tcga_patient,
                "patient_id_source": "tcga_patient_barcode",
                "case_id": case_id,
                "image_id": case_id,
                "volume_id": case_id,
                "original_case_id": case_id,
                "official_split": split_name,
                "tissue_organ": tissue_name,
                "num_instances": len(inst_list),
                "instance_label_path": canon_inst_rel,
                "image_paths": {"default": canon_img_rel},
                "label_path": canon_lbl_rel,
                "shape_hw": [h, w],
                "spacing": None,
                "orientation": None,
                "dimension_order": "HWC/HW",
                "affine_available": False,
                "tasks": {
                    "nuclei": {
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
                    "raw_image_path": raw_ref,
                    "raw_label_path": raw_ref,
                    "canonical_image_path": canon_img_rel,
                    "canonical_label_path": canon_lbl_rel,
                },
                "metadata_row": meta_row,
            }
            manifest_records.append(record)
            meta_rows.append(meta_row)

            key = "train_official_30" if split_name == "train" else "test_official_14"
            split_records[key].append(
                {
                    "case_id": case_id,
                    "patient_id": tcga_patient,
                    "tissue": tissue_name,
                    "num_instances": len(inst_list),
                    "fg_ratio": round(fg_ratio, 4),
                }
            )

    # Sort deterministically by case_id
    manifest_records.sort(key=lambda r: r["case_id"])
    meta_rows.sort(key=lambda r: r["case_id"])

    manifest_path = manifest_dir / "monuseg.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in manifest_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    meta_csv_path = meta_dir / "monuseg.csv"
    with open(meta_csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        for row in meta_rows:
            csv_row = {
                k: ("" if v is None else (json.dumps(v) if isinstance(v, list) else v))
                for k, v in row.items()
            }
            writer.writerow(csv_row)

    # Verify zero patient overlap between train and test
    train_recs = [r for r in manifest_records if r["official_split"] == "train"]
    test_recs = [r for r in manifest_records if r["official_split"] == "test"]
    train_pids = {r["patient_id"] for r in train_recs}
    test_pids = {r["patient_id"] for r in test_recs}
    overlap = train_pids & test_pids
    assert len(train_recs) == 30, f"Expected 30 train, got {len(train_recs)}"
    assert len(test_recs) == 14, f"Expected 14 test, got {len(test_recs)}"
    assert len(overlap) == 0, f"Patient overlap found: {overlap}"

    # Build deterministic 5-case organ-stratified support pool from official train (seed=42)
    rng = random.Random(42)
    by_organ = {}
    for r in train_recs:
        by_organ.setdefault(r["tissue_organ"], []).append(r)
    chosen_organs = ["Breast", "Kidney", "Liver", "Prostate", "Colon"]
    support_pool = []
    for org in chosen_organs:
        candidates = sorted(by_organ[org], key=lambda x: x["patient_id"])
        support_pool.append(rng.choice(candidates))
    support_pool.sort(key=lambda x: x["patient_id"])
    query_list = sorted(test_recs, key=lambda x: x["patient_id"])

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
    query_pids = [r["patient_id"] for r in query_list]

    ep_dir = EP_DIR / "monuseg_nuclei"
    ep_dir.mkdir(parents=True, exist_ok=True)
    ep_summary = {}
    for shot in [0, 1, 3, 5]:
        combos = [()] if shot == 0 else list(itertools.combinations(support_pool, shot))
        out_file = ep_dir / f"monuseg_nuclei_{shot}shot_seed42.jsonl"
        n_eps = 0
        with open(out_file, "w", encoding="utf-8") as f:
            for fold_idx, sup_combo in enumerate(combos):
                sup_entries = [make_entry(r, is_support=True) for r in sup_combo]
                sup_pids = [r["patient_id"] for r in sup_combo]
                for q_rec in query_list:
                    ep = {
                        "episode_id": f"monuseg_nuclei_fold{fold_idx}_seed42_{q_rec['case_id']}",
                        "dataset": "monuseg",
                        "task": "nuclei",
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
                            "query_patient_ids": query_pids,
                            "query_exclusion_patient_ids": support_pool_pids,
                            "query_pool_size_full": len(query_list),
                            "query_num_requested": None,
                            "query_num_effective": len(query_list),
                            "query_num_truncated": False,
                            "query_sort_policy": "pid_lex",
                            "query_exclusion_scope": "official_train_support_official_test_query",
                            "support_subset_policy": "organ_stratified_seed42",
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

    split_info = {
        "dataset": "monuseg",
        "source": "hf://RationAI/MoNuSeg (MICCAI 2018 official 30 train + 14 test)",
        "counts": {
            "official_train_2018": len(train_recs),
            "official_test_2018": len(test_recs),
            "total_canonical": len(manifest_records),
            "excluded_2020_extended_train": len(split_records["train_extended_2020_excluded_7"]),
        },
        "patient_overlap_train_test": 0,
        "support_pool_5": [
            {"case_id": r["case_id"], "patient_id": r["patient_id"], "tissue": r["tissue_organ"]}
            for r in support_pool
        ],
        "episodes": ep_summary,
        "excluded_2020_extended_train": split_records["train_extended_2020_excluded_7"],
    }
    with open(meta_dir / "monuseg_split_info.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    print("MoNuSeg conversion complete!")
    print(json.dumps(split_info["counts"], indent=2))
    print("Support pool (5):", [x["case_id"] + "(" + x["tissue"] + ")" for x in split_info["support_pool_5"]])
    print("Episodes:", {k: (v["folds"], v["episodes"]) for k, v in ep_summary.items()})


if __name__ == "__main__":
    main()

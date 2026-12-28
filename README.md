# MedICL-Bench

**MedICL-Bench: Paired-intervention benchmarking of medical visual in-context learning across modalities and interfaces**

Xiangyu Li, Huamin Wang, Long Bai\*, Ran Su\* (*\*Corresponding authors*)

<p align="center">
  <img src="assets/fig1_overview.png" alt="MedICL-Bench Overview" width="100%">
</p>

## Overview

**MedICL-Bench** is a paired-intervention benchmark for evaluating frozen medical visual in-context learning (ICL) systems across **10 imaging modalities**, **19 public datasets (23 splits)**, **43 anatomical and pathological targets**, and **13 frozen systems** spanning **four prediction interfaces** (pixel-space image generation, JSON-polygon VLMs, specialist visual ICL networks, and frozen spatial prompting paired with SAM2.1).

Holding each clinical query fixed while perturbing support labels, requested structures, support images, decoding interfaces, or target presence, MedICL-Bench separates contextual adaptation from semantic priors, contour serialization ceilings, and invalid-output inflation across **54,716 deduplicated formal evaluations** and **1,680 ground-truth polygon calibrations**.

### Evaluation Dimensions

| Dimension | Tasks & Paired Probes | Key Question |
| :--- | :--- | :--- |
| **1. Contextual Rule Following & Target Selection** | Symbol Mapping (98 queries, 5 modalities), Label-Flip Conflict (50 queries), Paired Box Switching (10 images), Mask Target-Switch (20 images), Shuffled-Pair & Mask-Only Controls | Do frozen models genuinely follow visual examples when they conflict with pretrained labels or competing structures on the same scan? |
| **2. Cross-Modality Delineation & Output Interfaces** | Lean-151 (10 modalities, 43 targets, 0/1/3/5-shot), Full-6737 Concordance (40,422 specialist episodes), Polygon Reconstruction Ceiling (420 GT masks × 4 budgets), Frozen SAM2.1 Spatial Prompting, Clinical Morphometry | How much delineation error stems from localization versus contour representation constraints imposed by the output interface? |
| **3. Absent-Target Reliability & Systemic Agreement** | Three-State Negative-Slice Scoring (`R/F/U` on 32 negative CT/MR/PET slices + 1→3-shot transitions), Five-Split Support Stability, Failure & Cost Audits, Cross-Task Spearman Agreement | Do systems abstain reliably on absent-target slices without masking formatting failures as valid empty outputs? |

## Repository Structure

```text
MedICL-Bench/
├── medicl_bench/        # Core library: 43-target catalog, data I/O, contour codec, metrics, prompts, API clients
├── scripts/             # Dataset preparation, manifest builders, open/API inference runners, and scoring utilities
├── manifests/           # 7 formal evaluation manifests (metadata & splits only; no raw clinical images)
├── analysis/            # De-identified offline result vectors, audit checks, and publication figure scripts
├── assets/              # Overview figure for documentation
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template (API endpoints & local paths)
└── LICENSE              # MIT License (code only; source datasets follow original terms)
```

## Released Evaluation Artifacts (`v1.0.0`)

To keep `git clone` fast while supporting end-to-end auditing, **formal manifests** are tracked directly in [`manifests/`](manifests/README.md), and the **54,716 deduplicated formal model predictions and 5,244 binary predicted masks** are hosted on [GitHub Releases (`v1.0.0`)](https://github.com/xiangyuli-bio/MedICL-Bench/releases/tag/v1.0.0):

| Artifact | Size | Contents |
| :--- | ---: | :--- |
| [`manifests/`](manifests/README.md) (in repo) | 3.4 MB | All 7 formal evaluation manifests (`lean_151_4shots`, `full_6737_4shots.jsonl.gz`, `controls_226`, `stability_44`, `task1_classification`, `task2_grounding_box`, `task4_negative_slices`). |
| [`MedICL-Bench_predictions_jsonl_v1.0.0.tar.gz`](https://github.com/xiangyuli-bio/MedICL-Bench/releases/download/v1.0.0/MedICL-Bench_predictions_jsonl_v1.0.0.tar.gz) | 4.82 MB | All **54,716** deduplicated formal prediction records across 7 suites and 13 frozen systems (de-identified, canonical model IDs). |
| [`MedICL-Bench_predicted_masks_v1.0.0.tar.gz`](https://github.com/xiangyuli-bio/MedICL-Bench/releases/download/v1.0.0/MedICL-Bench_predicted_masks_v1.0.0.tar.gz) | 16.17 MB | **5,244** binary predicted segmentation masks (`{0, 255}` PNGs; no raw clinical images). |
| [`release_summary_v1.0.0.json`](https://github.com/xiangyuli-bio/MedICL-Bench/releases/download/v1.0.0/release_summary_v1.0.0.json) & [`SHA256SUMS.txt`](https://github.com/xiangyuli-bio/MedICL-Bench/releases/download/v1.0.0/SHA256SUMS.txt) | 10 KB | Exact per-suite / per-system episode and mask counts plus SHA-256 verification checksums. |

## Quickstart: Offline Verification & Figure Reproduction

All primary numerical tables, statistical tests (exact Wilcoxon signed-rank, Holm–Bonferroni corrections, exact McNemar switching tests, within-target bootstrap CIs), and publication figures can be verified **offline without GPUs, API keys, or raw dataset downloads**:

```bash
pip install -r requirements.txt

# 1. Verify all primary scores, transitions, rank correlations, and 1,000-replicate bootstrap CIs
python analysis/check_results.py --bootstrap

# 2. Export audited summary tables
python analysis/export_audit_tables.py

# 3. Verify LaTeX manuscript tables against stored results (pass path to main.tex)
python analysis/check_manuscript.py /path/to/main.tex

# 4. Regenerate publication figures (Figs. 1–6 into ./figures/)
python analysis/generate_cns6_figures.py
python analysis/generate_overview_and_qualitative.py
```

> **Note on fonts:** Set `MEDICL_FONT_DIR` to a directory containing Times New Roman `.ttf` files if exact journal typography is needed when regenerating figures. See [analysis/README.md](analysis/README.md) for full details on each JSON/CSV asset and archive rebuild provenance.

## Full Benchmark Reproduction (Datasets & Inference)

1. **Environment setup**:
   Copy `.env.example` to `.env` and configure `MEDICL_BENCH_ROOT` plus any API credentials needed for routed endpoints:
   ```bash
   cp .env.example .env
   ```
2. **Prepare public datasets**:
   Obtain the 19 public medical imaging datasets from their respective providers under their original licenses (MSD, WORD, FLARE 2024–2025 Task 3, PSMA/FDG PET, REFUGE, FIVES, Duke DME, RETOUCH, ISIC 2017, Shenzhen CXR, PanDental, Kvasir-SEG, CAMUS, GlaS, and MoNuSeg). Prepare histopathology cohorts with:
   ```bash
   python scripts/prepare_glas.py
   python scripts/prepare_monuseg.py
   ```
3. **Build evaluation manifests**:
   ```bash
   python scripts/build_benchmark_manifests.py
   python scripts/build_stage2_full_manifests.py
   python scripts/build_multitask_manifests.py
   python scripts/build_variance_probe_manifests.py
   ```
4. **Run frozen models & polygon ceilings**:
   ```bash
   # Ground-truth polygon reconstruction ceiling (420 masks x 4 budgets = 1,680 calibrations)
   python scripts/run_format_ceiling.py

   # Local open-weight models (SegGPT, UniverSeg, Qwen3-VL, MedGemma 2, Qwen-Image-Edit, SAM2.1)
   python scripts/run_open_models_h200.py --help
   python scripts/run_multitask_h200.py --help

   # Routed API endpoints
   python scripts/run_api_benchmark.py --help
   python scripts/run_multitask.py --help
   ```
5. **Score predictions & run statistical audits**:
   ```bash
   python scripts/evaluate_predictions.py
   python scripts/eval_multitask_derived.py
   python scripts/evaluate_media_stats.py
   ```

## Data & License Notice

- Source code in this repository is released under the [MIT License](LICENSE).
- All 19 constituent clinical imaging datasets are distributed by their original providers under their respective access and reuse terms; raw medical datasets and model weights are not redistributed in this repository.
- De-identified score vectors and figure panel assets under `analysis/` are provided strictly to support independent verification and reproduction of the manuscript results.

## Citation

If you find MedICL-Bench useful in your research, please cite:

```bibtex
@article{li2026mediclbench,
  title   = {MedICL-Bench: Paired-intervention benchmarking of medical visual in-context learning across modalities and interfaces},
  author  = {Li, Xiangyu and Wang, Huamin and Bai, Long and Su, Ran},
  journal = {Medical Image Analysis},
  year    = {2026},
  note    = {Under review}
}
```

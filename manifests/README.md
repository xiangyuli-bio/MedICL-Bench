# MedICL-Bench Formal Evaluation Manifests

This directory contains the **7 formal evaluation manifests** defining every episode reported in the MedICL-Bench manuscript. All manifests store only metadata, relative source dataset paths, slice indices, support/query case pairings, and task instructions—no raw clinical imaging pixels are redistributed here.

| Manifest File | Episodes | Systems Evaluated | Role in MedICL-Bench |
| :--- | ---: | ---: | :--- |
| `lean_151_4shots.jsonl` | 604 | 13 (11 × 4 shots + 2 specialists × 3 shots = 7,550) | Stratified 10-modality, 43-target cross-system delineation backbone (`0/1/3/5-shot`). |
| `full_6737_4shots.jsonl.gz` | 26,948 | 2 specialists × 3 shots = 40,422 (39,516 net of Lean-151) | Complete 6,737 query–target delineation collection for Lean–Full concordance checks. |
| `controls_226.jsonl` | 226 | 13 (2,938) | Paired mask counterfactual suite: Example-Defined (66), Mask Target-Switch (80), Shuffled-Pair (40), and Mask-Only (40). |
| `stability_44.jsonl` | 44 | 13 (572) | Four additional disjoint one-shot support splits across 11 targets (combined with the baseline split for five-split support stability). |
| `task1_classification.jsonl` | 442 | 6 complete VLMs (2,652) | Conventional recognition, 5-modality arbitrary symbol mapping (98 queries), and paired ISIC/GlaS label-conflict probes (50 queries). |
| `task2_grounding_box.jsonl` | 152 | 6 complete VLMs (912) | 10-modality named spatial grounding (33 queries × 4 shots) and paired multi-structure box switching (10 images / 20 directed requests). |
| `task4_negative_slices.jsonl` | 64 | 9 (576) | 32 absent-target negative slices across CT liver, MR liver, MR brain tumor, and PET liver at 1 and 3 shots. |

Summing across all formal suites (net of the 906 overlapping specialist Lean-151 episodes in Full-6737) yields exactly **54,716 deduplicated formal evaluations**.

## Usage

Decompress `full_6737_4shots.jsonl.gz` before running full-scale specialist evaluations:

```bash
gunzip -k manifests/full_6737_4shots.jsonl.gz
```

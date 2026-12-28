# MedICL-Bench analysis for the revised manuscript

The project root is the directory containing main.tex. Typesetting uses the six existing vector PDFs and requires no Python setup. Compile with pdfLaTeX and BibTeX, or run latexmk -pdf main.tex. The separate highlights file is an export for the submission system.

## Checks that run without the model archive

Use Python 3.9 or later with NumPy, SciPy, Matplotlib and Pillow. The local checks used NumPy 2.0.2, SciPy 1.13.1 and Matplotlib 3.9.4. Set MEDICL_FONT_DIR to a directory containing the licensed Times New Roman TTF files for figure regeneration. No trained models, API calls or image downloads are required for the following commands.

    python analysis/check_results.py --bootstrap
    python analysis/check_manuscript.py
    python analysis/export_audit_tables.py
    python analysis/generate_cns6_figures.py
    python analysis/generate_overview_and_qualitative.py

The last two commands replace the figure PDFs. The quantitative script produces Figs. 2, 4 and 5. The other script produces Figs. 1, 3 and 6. Set MEDICL_FIGURE_EXPORT to a separate directory for optional SVG and PNG copies.

The numerical checks cover the strict Dice scores, 50 model and shot combinations, paired signed-rank tests, rank correlations, target means, switch and negative-slice transitions, and manuscript prose/table consistency. Secondary archived summaries (including pixel-level surface distances, pooled pathology counts, per-mask polygon calibrations and stage API charges in Tables A.11, A.13, A.14 and A.20) originate from the restricted experiment archive rather than the de-identified offline JSON files. For ten modalities, zero paired differences are removed before enumerating all sign assignments. Reproduction of the 1,000 percentile replicates uses seed 42 and the original order of records and targets within modalities. Preserve the JSON order. These are intervals for the selected setting conditional on the target set, not selection-adjusted intervals.

## Included data

- scores_by_shot.csv contains the 50 Lean-151 rows. The legacy column retains raster equality solely for comparison. An empty extent field means that the corresponding calculation was unavailable or outside the analysis.
- split_check.csv contains the 23 five-shot delineation configurations and two GlaS classification settings. Zero common case keys cannot establish patient identity where the key is derived from the case.
- export_vectors.json contains aligned, identifier-free query scores and the ordered key means used for bootstrap sampling. No person-level linkage table is included.
- audit_archive.json contains the strict and legacy summaries, distance denominators, Full-6737 and reduced-set target means, and paired prompt comparisons. In the Full results, record means first average within each source key. The query alternative gives every image equal weight. Reduced sets exclude shared query–target pairs and may contain related images.
- audit_probes.json contains the overlap sensitivity, label contingency tables, switches, retries and negative-slice threshold tests. Each contingency table lists GPT alone, both, Qwen alone and neither. The threshold 0 denotes exactly zero foreground.
- audit_geometry.json reports mask availability and both extent definitions. Only axis_specific enters the revised table. Missing source PNG files are never interpreted as predicted empty masks.
- plotdata.json, supplement.json, paired.json, reanalysis.json, mask_results.json, pathology_pairs.json, gallery.json and workflow_assets.json supply numerical panels and the illustrated examples. These include images from the original manuscript. Their reuse remains subject to the source terms.

## Rebuilding from the restricted experiment archive

The next commands are for custodians of the original archive. Run them from the benchmark root, using an absolute path in ANALYSIS to a writable copy of this directory. They read benchmark_manifests, predictions, canonical metadata and cached source data. The original medicl_bench package and scripts/evaluate_media_stats.py must be importable. Geometry additionally needs OpenCV, nibabel, Pillow and the stored prediction PNGs. The original data loader can use configured source storage if its cache is incomplete.

    python "$ANALYSIS/audit_archive.py"
    python "$ANALYSIS/audit_probes.py"
    python "$ANALYSIS/audit_geometry.py"
    python "$ANALYSIS/export_vectors.py"
    python "$ANALYSIS/check_results.py" --refresh --bootstrap
    python "$ANALYSIS/export_audit_tables.py"

The four archive scripts write adjacent JSON files. Refresh updates plotting summaries from the audited vectors. After a change to the underlying cohort, regenerate and inspect the tables and captions before publication. The other export scripts and score_predictions.py are source-specific utilities for the original experiment tree and emit JSON to standard output. The archive, model weights, private paths and credentials are not distributed with the manuscript.

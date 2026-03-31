# scripts/

This public snapshot keeps only the scripts needed to rerun the evidence-map workflow used for the included manuscript build.

## Included scripts
- `00_fetch_openalex.py` — retrieve OpenAlex query packs and write normalized raw CSVs.
- `00z_reset_project.py` — archive or purge prior run artifacts before a clean rerun.
- `01_ingest_records.py` — merge and normalize raw exports.
- `02_deduplicate_records.py` — deduplicate by OpenAlex ID, DOI, and title/year matching.
- `03_prepare_title_abstract_screening.py` — create the audit sheet used for annotation-only triage.
- `04b_ml_autoscreen_title_abstract.py` — add seedless weak-supervision labels, scores, and uncertainty estimates.
- `04d_make_core_analytic_set.py` — select the analytic set; in this manuscript snapshot all deduplicated records were retained.
- `06_compute_prisma.py` — compute PRISMA-style flow counts.
- `09_generate_manuscript_artifacts.py` — regenerate tables and figures used in the manuscript.
- `10_theme_modeling.py` — regenerate candidate themes and the theme-size figure.
- `ml_screening.py`, `utils.py`, `weak_supervision.py` — helper modules used by the scripts above.
- `run_all.sh` — convenience wrapper that reproduces the annotation-only workflow from OpenAlex.

## Intentionally omitted from the original working folder
The original ZIP also contained optional or legacy utilities for interactive screening, full-text tracking, second-coder agreement checks, auto-exclusion audits, and duplicated standalone figure scripts. Those files were removed here to keep the public repository focused on what is needed for this manuscript.

# Pipeline overview

The public snapshot keeps a minimal, manuscript-focused version of the original pipeline.

## Workflow stages

### 00 — Retrieve from OpenAlex (optional)
- `scripts/00_fetch_openalex.py` retrieves query packs from OpenAlex and writes `data/raw/*.csv`.

### 01 — Ingest and normalize
- `scripts/01_ingest_records.py` merges the raw exports into a harmonized schema.

### 02 — Deduplicate
- `scripts/02_deduplicate_records.py` removes duplicates by OpenAlex ID, DOI, and title/year matching.

### 03 — Prepare title/abstract audit sheet
- `scripts/03_prepare_title_abstract_screening.py` writes `outputs/title_abstract_screening.csv`.

### 04 — Annotation-only seedless triage
- `scripts/04b_ml_autoscreen_title_abstract.py` applies transparent weak supervision and adds model scores and uncertainty estimates.
- `scripts/04d_make_core_analytic_set.py` creates the analytic set. In the archived manuscript build, all deduplicated records were retained.

### 06 — PRISMA-style counts
- `scripts/06_compute_prisma.py` writes `outputs/prisma_counts.json`, `outputs/prisma_flow.csv`, and `outputs/prisma_tikz.tex`.

### 09 — Manuscript artifacts
- `scripts/09_generate_manuscript_artifacts.py` regenerates the manuscript tables and figures from the pipeline outputs.

### 10 — Candidate themes
- `scripts/10_theme_modeling.py` generates `outputs/theme_topics.csv`, `outputs/theme_assignments.csv`, `outputs/theme_coding_sheet.csv`, and `outputs/fig_theme_sizes.pdf`.

## Public-snapshot scope
Removed from the original working folder were IJETHE submission materials, duplicate ZIP bundles, archived prior runs, the embedded `.git/` directory, macOS metadata files, unrelated appendix/protocol TeX files, and optional screening utilities not needed for this manuscript snapshot.

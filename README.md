# Online graduate micro-credentialing OpenAlex evidence-map pipeline

This repository is a **clean, GitHub/Zenodo-ready public snapshot** of the materials supporting the manuscript:

> **Learning Pathways and Credential Signals in Online Graduate Micro-Credentialing: An OpenAlex Evidence Map**

It was prepared from the uploaded working folder by removing unrelated submission material, duplicate ZIP bundles, archived runs, macOS metadata, and other legacy files, while keeping the pieces needed for **reproducibility** and **auditability**.

## What is included
- archived OpenAlex query exports used in the working snapshot
- normalized and deduplicated pipeline data
- the annotation-only seedless triage sheet with per-record scores and rule activations
- manuscript-ready figures and LaTeX tables
- candidate-theme outputs and validated evidence-map typology assignments
- typology-validation scripts, audit sample files, and validation summary outputs
- the manuscript PDF and Supplementary File S1
- a minimal script set to rerun the workflow
- `CITATION.cff` and `.zenodo.json` for GitHub/Zenodo release metadata

## Archived run summary
- Records retrieved: **2,535**
- Duplicates removed: **385**
- Deduplicated records retained in analytic set: **2,150**
- Typology-eligible subset: **281**
- Classifiable typology subset: **223**
- Learning-first × Stackable: **74**
- Signal-first × Stackable: **57**
- Learning-first × Standalone: **75**
- Signal-first × Standalone: **17**
- Hand-coded typology audit sample: **100** records (full-quadrant agreement **80.0%**, Cohen's $\kappa = 0.73$)

## Repository layout
- `scripts/` — minimal rerunnable pipeline
- `data/` — archived raw and processed run artifacts
- `outputs/` — audit artifacts, figures, tables, theme-model outputs, and typology-validation summaries
- `supplementary/` — Supplementary File S1 plus machine-readable rule tables
- `manuscript/` — manuscript PDF
- `docs/` — reproducibility guide, data dictionary, file manifest, FAQ, and release checklist

## Quick start
### Inspect the archived run
Open the files already included in `outputs/`, `supplementary/`, and `manuscript/`.

### Rebuild the manuscript artifacts from the bundled raw exports
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 scripts/01_ingest_records.py
python3 scripts/02_deduplicate_records.py --fast
python3 scripts/03_prepare_title_abstract_screening.py
python3 scripts/04b_ml_autoscreen_title_abstract.py --seedless --include-threshold 2 --exclude-threshold -1 --resolve-uncertain maybe --write-latex-snippet
python3 scripts/04d_make_core_analytic_set.py --top-pct 1.0 --candidate-policy not_exclude
python3 scripts/06_compute_prisma.py --write_tikz
python3 scripts/09_generate_manuscript_artifacts.py
python3 scripts/10_theme_modeling.py --method nmf --n-themes 12
python3 scripts/09b_generate_validated_typology.py
python3 scripts/11_validate_typology.py
```

### Re-run retrieval from OpenAlex
The archived raw exports preserve the executed query windows in the working snapshot:
- Pack A: `microcred_online_grad_recent_2020_2026`
- Pack B: `microcred_ecosystem_baseline_2010_2026`

See `docs/REPRODUCIBILITY.md` for the exact commands.

## What was removed from the original working folder
- IJETHE submission materials
- duplicate ZIP bundles (`data.zip`, `outputs.zip`, `figure_scripts.zip`)
- archived prior runs under `archive/`
- the embedded `.git/` directory
- macOS metadata files (`.DS_Store`, `__MACOSX/`)
- unrelated appendix/protocol TeX files
- optional full-text, second-coder, and auto-exclusion utilities not needed for this manuscript snapshot
- stale backup CSVs and internal notes files

## Release notes
Before the first public release, update the placeholder GitHub URL in `CITATION.cff`. A short release checklist is provided in `docs/RELEASE_CHECKLIST.md`.

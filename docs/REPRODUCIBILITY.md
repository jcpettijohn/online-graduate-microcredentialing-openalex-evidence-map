# Reproducibility guide

This repository supports three levels of reuse.

## 1) Inspect the archived run artifacts (fastest)
Open the files already included in:
- `data/raw/`
- `data/processed/`
- `outputs/`
- `supplementary/`
- `manuscript/`

This is the quickest path for peer-review auditability because no network access is required.

## 2) Rebuild the manuscript artifacts from the bundled raw exports
From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python3 scripts/01_ingest_records.py
python3 scripts/02_deduplicate_records.py --fast
python3 scripts/03_prepare_title_abstract_screening.py

python3 scripts/04b_ml_autoscreen_title_abstract.py   --seedless   --include-threshold 2   --exclude-threshold -1   --resolve-uncertain maybe   --write-latex-snippet

python3 scripts/04d_make_core_analytic_set.py --top-pct 1.0 --candidate-policy not_exclude
python3 scripts/06_compute_prisma.py --write_tikz
python3 scripts/09_generate_manuscript_artifacts.py
python3 scripts/10_theme_modeling.py --method nmf --n-themes 12
```

## 3) Re-run retrieval from OpenAlex
The archived raw exports preserve the executed query windows used in the working snapshot:
- Pack A: `microcred_online_grad_recent_2020_2026`
- Pack B: `microcred_ecosystem_baseline_2010_2026`

To rerun from the API instead of the archived raw CSVs:

```bash
python3 scripts/00_fetch_openalex.py --mailto "you@university.edu" --pack microcred_online_grad_recent_2020_2026 --from-date 2020-01-01 --to-date 2026-12-31 --max-records 20000 --outfile data/raw/openalex_microcred_packA_2020_2026.csv

python3 scripts/00_fetch_openalex.py --mailto "you@university.edu" --pack microcred_ecosystem_baseline_2010_2026 --from-date 2010-01-01 --to-date 2026-12-31 --max-records 25000 --outfile data/raw/openalex_microcred_packB_2010_2026.csv
```

Then continue with the rebuild steps above.

## Notes
- OpenAlex is a living index, so later reruns can drift from the archived counts.
- The pipeline still supports a legacy environment variable, `MOSAIC_SCREENING_ROOT`, if you need to force the project root for path resolution.
- The archived manuscript build retained all deduplicated records in the analytic set; the seedless triage step was used for annotation and auditability rather than automated exclusion.

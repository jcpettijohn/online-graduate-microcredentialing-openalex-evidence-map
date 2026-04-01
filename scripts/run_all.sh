#!/usr/bin/env bash
set -euo pipefail

# End-to-end runner for the annotation-only evidence-map workflow.
#
# Usage:
#   ./scripts/run_all.sh you@university.edu
#
# What it does:
# - optionally re-fetches the two OpenAlex query packs used in the archived run
# - ingests and deduplicates the records
# - computes seedless triage scores without auto-including or auto-excluding any records
# - retains all deduplicated records in the analytic set
# - regenerates PRISMA counts, manuscript figures/tables, theme-model artifacts, and typology-validation artifacts

MAILTO="${1:-}"
if [[ -z "${MAILTO}" ]]; then
  echo "Usage: $0 you@university.edu"
  exit 1
fi

python3 scripts/00z_reset_project.py --archive || true

python3 scripts/00_fetch_openalex.py \
  --mailto "${MAILTO}" \
  --pack microcred_online_grad_recent_2020_2026 \
  --from-date 2020-01-01 \
  --to-date 2026-12-31 \
  --max-records 20000 \
  --outfile data/raw/openalex_microcred_packA_2020_2026.csv

python3 scripts/00_fetch_openalex.py \
  --mailto "${MAILTO}" \
  --pack microcred_ecosystem_baseline_2010_2026 \
  --from-date 2010-01-01 \
  --to-date 2026-12-31 \
  --max-records 25000 \
  --outfile data/raw/openalex_microcred_packB_2010_2026.csv

python3 scripts/01_ingest_records.py
python3 scripts/02_deduplicate_records.py --fast
python3 scripts/03_prepare_title_abstract_screening.py

python3 scripts/04b_ml_autoscreen_title_abstract.py \
  --seedless \
  --include-threshold 2 \
  --exclude-threshold -1 \
  --resolve-uncertain maybe \
  --write-latex-snippet

python3 scripts/04d_make_core_analytic_set.py \
  --top-pct 1.0 \
  --candidate-policy not_exclude

python3 scripts/06_compute_prisma.py --write_tikz
python3 scripts/09_generate_manuscript_artifacts.py
python3 scripts/10_theme_modeling.py --method nmf --n-themes 12
python3 scripts/09b_generate_validated_typology.py
python3 scripts/11_validate_typology.py

echo ""
echo "Done. See outputs/ for audit artifacts, figures, tables, and theme-model outputs."

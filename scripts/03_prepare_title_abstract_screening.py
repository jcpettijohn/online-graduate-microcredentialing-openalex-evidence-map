"""03_prepare_title_abstract_screening.py

Create a *title/abstract screening sheet* from deduplicated records.

Screening options
-----------------
You can screen in any of three ways:

1) **Spreadsheet/manual**: open `outputs/title_abstract_screening.csv` and fill
   `ta_decision` (include|exclude|maybe).

2) **Interactive CLI**: `python scripts/04_screen_cli.py --stage title_abstract`.

3) **ML-assisted triage**: `scripts/04b_ml_autoscreen_title_abstract.py` can
   auto-fill high-confidence decisions and write model scores to the same file.

This script is intentionally idempotent: it writes a fresh screening sheet
from `data/processed/records_deduped.csv`. If you want to preserve existing
manual decisions, do *not* re-run this script unless you have backups.

Output
------
- outputs/title_abstract_screening.csv
- outputs/title_abstract_screening.xlsx (optional)

Decision fields (to be filled by coders or ML)
---------------------------------------------
- ta_decision: include|exclude|maybe
- ta_reason: reason code (e.g., TA01) if exclude
- ta_notes: free text
- ta_coder: initials/name
- ta_timestamp: ISO timestamp

ML + core-set fields (populated downstream)
------------------------------------------
- ta_seed: seed flag for human-seeded ML (04a)
- ta_priority: optional ordering hint (04a)
- ta_model_score: model-estimated P(include) in [0,1]
- ta_model_score_std: ensemble disagreement (lower = more stable)
- ta_decision_source: provenance tag (manual vs ML)

- ta_core: 1 if selected into a "core analytic set" (04d)
- ta_core_rank: 1..N rank within core analytic set
- ta_core_method: short descriptor of the selection logic

Why include `source_query`?
--------------------------
When using OpenAlex, we capture the *query string* that retrieved each record.
Keeping it visible supports auditability and enables stratified sampling/quotas
when selecting a core analytic subset.
"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from utils import OUTPUTS_DIR, PROCESSED_DIR, ensure_dirs, write_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infile",
        type=str,
        default=str(PROCESSED_DIR / "records_deduped.csv"),
        help="Input deduplicated records CSV",
    )
    parser.add_argument(
        "--xlsx",
        action="store_true",
        help="Also export an XLSX version (requires openpyxl)",
    )
    args = parser.parse_args()

    ensure_dirs()

    infile = Path(args.infile)
    if not infile.exists():
        raise SystemExit(f"Missing {infile}. Run scripts/02_deduplicate_records.py first.")

    df = pd.read_csv(infile, dtype=str).fillna("")

    # Core columns we want coders (and downstream scripts) to see.
    # NOTE: several columns are optional depending on source. We create them
    # if missing to keep schemas stable across runs.
    view_cols = [
        "record_id",
        "database",
        "source_query",
        "type",
        "openalex_id",
        "cited_by_count",
        "title",
        "year",
        "authors",
        "publication",
        "doi",
        "url",
        "abstract",
        "keywords",
    ]

    for c in view_cols:
        if c not in df.columns:
            df[c] = ""

    out = df[view_cols].copy()

    # Add screening columns
    out["ta_decision"] = ""
    out["ta_reason"] = ""
    out["ta_notes"] = ""
    out["ta_coder"] = ""
    out["ta_timestamp"] = ""

    # Optional ML-assisted screening columns (populated by scripts/04a and 04b)
    out["ta_seed"] = ""
    out["ta_priority"] = ""
    out["ta_model_score"] = ""
    out["ta_model_score_std"] = ""
    out["ta_decision_source"] = ""

    # Optional core analytic subset columns (populated by scripts/04d)
    out["ta_core"] = ""
    out["ta_core_rank"] = ""
    out["ta_core_method"] = ""

    out_csv = OUTPUTS_DIR / "title_abstract_screening.csv"
    write_csv(out_csv, out)

    print(f"Wrote {out_csv} ({out.shape[0]} records for title/abstract screening)")

    if args.xlsx:
        out_xlsx = OUTPUTS_DIR / "title_abstract_screening.xlsx"
        out.to_excel(out_xlsx, index=False)
        print(f"Wrote {out_xlsx}")


if __name__ == "__main__":
    main()

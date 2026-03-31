"""06_compute_prisma.py

Compute PRISMA-style counts for the evidence-map pipeline and optionally
write a LaTeX/TikZ flow-diagram snippet.

This pipeline is frequently used for *evidence mapping* (metadata-driven corpus
construction + auditable triage) rather than a classic full-text systematic
review. For that reason, the default mode is:

- evidence_map (default): flow ends at the query-stratified core analytic set.

You can still request a classic review-style flow if you have full-text
screening artifacts:

- review: includes full-text eligibility and included/excluded counts.

Outputs
-------
- outputs/prisma_counts.json
- outputs/prisma_flow.csv
- outputs/prisma_tikz.tex (when --write_tikz is set)

"""

# Reviewed/updated for micro-credential pipeline: 2026-01-23

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from utils import OUTPUTS_DIR, PROCESSED_DIR, ensure_dirs, read_csv_flexible, write_json, now_iso


@dataclass
class PrismaCounts:
    identification_total: int = 0
    duplicates_removed: int = 0
    after_dedup: int = 0

    ta_screened: int = 0
    ta_excluded: int = 0
    ta_remaining: int = 0

    core_analytic_set: int = 0

    ft_assessed: Optional[int] = None
    ft_excluded: Optional[int] = None
    included: Optional[int] = None


def _count_decisions(df: pd.DataFrame, decision_col: str = "decision") -> Tuple[int, int, int]:
    """Return (include, exclude, maybe) counts for a screening sheet."""
    if df.empty or decision_col not in df.columns:
        return (0, 0, 0)
    d = df[decision_col].fillna("").astype(str).str.strip().str.lower()
    n_inc = int((d == "include").sum())
    n_exc = int((d == "exclude").sum())
    n_may = int((d == "maybe").sum())
    return (n_inc, n_exc, n_may)


def _safe_read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def compute_prisma_counts() -> Tuple[PrismaCounts, Dict[str, Any]]:
    """Compute counts from pipeline artifacts (robust to missing stages)."""
    counts = PrismaCounts()

    # Dedup report is the most reliable source for identification + duplicates
    dedup_report = _safe_read_json(PROCESSED_DIR / "dedup_report.json")
    if dedup_report:
        # Support both older and newer key schemas
        counts.identification_total = int(
            dedup_report.get("input_records")
            or dedup_report.get("n_records_input")
            or dedup_report.get("input")
            or 0
        )
        counts.after_dedup = int(
            dedup_report.get("deduped_records")
            or dedup_report.get("n_unique_records")
            or dedup_report.get("unique")
            or 0
        )
        counts.duplicates_removed = int(
            dedup_report.get("duplicates_removed")
            or dedup_report.get("n_duplicates_removed")
            or 0
        )

    # Fallback: infer identification_total from ingest artifacts
    if counts.identification_total == 0:
        ingest_report = _safe_read_json(PROCESSED_DIR / "ingest_report.json")
        if ingest_report.get("files"):
            try:
                counts.identification_total = int(sum(int(f.get("rows", 0)) for f in ingest_report["files"]))
            except Exception:
                counts.identification_total = 0

    if counts.identification_total == 0:
        ingested = PROCESSED_DIR / "records_ingested.csv"
        if ingested.exists():
            counts.identification_total = int(len(pd.read_csv(ingested)))

    # Fallback: infer after_dedup from deduped CSV
    if counts.after_dedup == 0:
        deduped = PROCESSED_DIR / "records_deduped.csv"
        if deduped.exists():
            counts.after_dedup = int(len(pd.read_csv(deduped)))

    # Title/abstract stage: default screened == after_dedup
    counts.ta_screened = counts.after_dedup

    # Prefer ML report for auto-exclusion + candidate pool sizes (seedless triage)
    ml_report = _safe_read_json(OUTPUTS_DIR / "ml_title_abstract_report.json")
    if ml_report.get("autoscreening"):
        auto = ml_report["autoscreening"]
        counts.ta_excluded = int(auto.get("n_auto_excluded", 0))
        # Candidate pool = unresolved (maybe) + auto-included (if any). We track unresolved.
        counts.ta_remaining = int(auto.get("n_uncertain", max(counts.ta_screened - counts.ta_excluded, 0)))
    else:
        # Fall back to explicit screening sheet decisions if present
        ta_sheet = OUTPUTS_DIR / "title_abstract_screening.csv"
        if ta_sheet.exists():
            df_ta = read_csv_flexible(ta_sheet)
            counts.ta_screened = int(len(df_ta))
            _, n_exc, _ = _count_decisions(df_ta, decision_col="decision")
            counts.ta_excluded = int(n_exc)
            counts.ta_remaining = int(len(df_ta) - n_exc)
        else:
            counts.ta_remaining = int(max(counts.ta_screened - counts.ta_excluded, 0))

    # Core analytic set
    core_path = OUTPUTS_DIR / "core_analytic_set.csv"
    if core_path.exists():
        counts.core_analytic_set = int(len(pd.read_csv(core_path)))
    else:
        counts.core_analytic_set = 0

    # Full-text screening (optional)
    ft_sheet = OUTPUTS_DIR / "fulltext_screening.csv"
    if ft_sheet.exists():
        df_ft = read_csv_flexible(ft_sheet)
        counts.ft_assessed = int(len(df_ft))
        n_inc, n_exc, _ = _count_decisions(df_ft, decision_col="decision")
        counts.ft_excluded = int(n_exc)
        counts.included = int(n_inc)

    nested: Dict[str, Any] = {
        "run_generated_utc": now_iso(),
        "identification": {"records_identified_total": counts.identification_total},
        "deduplication": {
            "duplicates_removed": counts.duplicates_removed,
            "records_after_duplicates_removed": counts.after_dedup,
        },
        "screening": {
            "records_screened_title_abstract": counts.ta_screened,
            "records_excluded_title_abstract": counts.ta_excluded,
            "records_remaining_candidate_pool": counts.ta_remaining,
            "core_analytic_set": counts.core_analytic_set,
        },
        "full_text": {
            "records_full_text_assessed": counts.ft_assessed,
            "records_full_text_excluded": counts.ft_excluded,
            "studies_included": counts.included,
        },
    }

    return counts, nested


def prisma_tikz(nested: Dict[str, Any], mode: str = "evidence_map") -> str:
    """Return a TikZ snippet for \\input{}.

    mode:
      - evidence_map: flow ends at the core analytic set (no full-text stage).
      - review: includes full-text eligibility and included counts when available.
    """
    ident = nested.get("identification", {})
    dedup = nested.get("deduplication", {})
    scr = nested.get("screening", {})
    ft = nested.get("full_text", {})

    n_ident = ident.get("records_identified_total", 0)
    n_dup_rm = dedup.get("duplicates_removed", 0)
    n_after = dedup.get("records_after_duplicates_removed", 0)
    n_scr = scr.get("records_screened_title_abstract", 0)
    n_ta_excl = scr.get("records_excluded_title_abstract", 0)
    n_core = scr.get("core_analytic_set", 0)

    n_ft = ft.get("records_full_text_assessed")
    n_ft_excl = ft.get("records_full_text_excluded")
    n_inc = ft.get("studies_included")

    if mode == "evidence_map":
        # Layout note:
        # The PRISMA diagram is typeset within a single-column figure. If the left
        # column boxes are too wide, the right "side" boxes can get squeezed or
        # pushed past the margins.
        #
        # These widths intentionally allocate more space to the right-hand column
        # (duplicates removed / excluded) by narrowing the left-hand boxes and
        # reducing horizontal node spacing.
        # If the "core analytic set" includes *all* screened records, avoid calling it a shortlist.
        # (This happens when you run 04d_make_core_analytic_set.py with --top-pct 1.0.)
        try:
            kept = max(int(n_scr) - int(n_ta_excl), 0)
        except Exception:
            kept = 0
        try:
            n_core_int = int(n_core)
        except Exception:
            n_core_int = 0

        core_label = (
            "Analytic set (all records retained)"
            if kept > 0 and n_core_int >= kept
            else "Core analytic set (query-stratified shortlist)"
        )

        tikz = rf"""
\begin{{tikzpicture}}[
  node distance=1.2cm and 0.6cm,
  box/.style={{draw, rounded corners, align=center, text width=0.56\linewidth, inner sep=6pt}},
  side/.style={{draw, rounded corners, align=left, text width=0.38\linewidth, inner sep=6pt}},
  arrow/.style={{-{{Stealth[length=2mm]}}, thick}}
]
\node (id) [box] {{Records identified via OpenAlex\\(n = {n_ident})}};
\node (dedup) [box, below=of id] {{Records after deduplication\\(n = {n_after})}};
\node (ta) [box, below=of dedup] {{Records screened (title/abstract)\\(n = {n_scr})}};
\node (core) [box, below=of ta] {{{core_label}\\(n = {n_core})}};

\node (dup) [side, right=of dedup] {{Duplicates removed\\(n = {n_dup_rm})}};
\node (excl) [side, right=of ta] {{Excluded at title/abstract\\(n = {n_ta_excl})}};

\draw [arrow] (id) -- (dedup);
\draw [arrow] (dedup) -- (ta);
\draw [arrow] (ta) -- (core);
\draw [arrow] (dedup) -- (dup);
\draw [arrow] (ta) -- (excl);
\end{{tikzpicture}}
"""
        return tikz.strip() + "\n"

    # review mode (classic)
    n_ft = 0 if n_ft is None else n_ft
    n_ft_excl = 0 if n_ft_excl is None else n_ft_excl
    n_inc = n_core if n_inc is None else n_inc

    tikz = rf"""
\begin{{tikzpicture}}[
  node distance=1.2cm and 0.6cm,
  box/.style={{draw, rounded corners, align=center, text width=0.56\linewidth, inner sep=6pt}},
  side/.style={{draw, rounded corners, align=left, text width=0.38\linewidth, inner sep=6pt}},
  arrow/.style={{-{{Stealth[length=2mm]}}, thick}}
]
\node (id) [box] {{Records identified\\(n = {n_ident})}};
\node (dedup) [box, below=of id] {{Records after deduplication\\(n = {n_after})}};
\node (ta) [box, below=of dedup] {{Records screened (title/abstract)\\(n = {n_scr})}};
\node (ft) [box, below=of ta] {{Full-text assessed\\(n = {n_ft})}};
\node (inc) [box, below=of ft] {{Studies included\\(n = {n_inc})}};

\node (dup) [side, right=of dedup] {{Duplicates removed\\(n = {n_dup_rm})}};
\node (tae) [side, right=of ta] {{Excluded at title/abstract\\(n = {n_ta_excl})}};
\node (fte) [side, right=of ft] {{Full-text excluded\\(n = {n_ft_excl})}};

\draw [arrow] (id) -- (dedup);
\draw [arrow] (dedup) -- (ta);
\draw [arrow] (ta) -- (ft);
\draw [arrow] (ft) -- (inc);
\draw [arrow] (dedup) -- (dup);
\draw [arrow] (ta) -- (tae);
\draw [arrow] (ft) -- (fte);
\end{{tikzpicture}}
"""
    return tikz.strip() + "\n"


def prisma_flow_df(nested: Dict[str, Any]) -> pd.DataFrame:
    """Flat PRISMA counts table for export."""
    ident = nested.get("identification", {})
    dedup = nested.get("deduplication", {})
    scr = nested.get("screening", {})
    ft = nested.get("full_text", {})

    rows = [
        ("Identification", "Records identified (total)", ident.get("records_identified_total", "")),
        ("Deduplication", "Duplicates removed", dedup.get("duplicates_removed", "")),
        ("Deduplication", "Records after duplicates removed", dedup.get("records_after_duplicates_removed", "")),
        ("Screening", "Records screened (title/abstract)", scr.get("records_screened_title_abstract", "")),
        ("Screening", "Records excluded (title/abstract)", scr.get("records_excluded_title_abstract", "")),
        ("Screening", "Candidate pool remaining", scr.get("records_remaining_candidate_pool", "")),
        ("Selection", "Core analytic set", scr.get("core_analytic_set", "")),
        ("Full text", "Full-text assessed", ft.get("records_full_text_assessed", "")),
        ("Full text", "Full-text excluded", ft.get("records_full_text_excluded", "")),
        ("Included", "Studies included", ft.get("studies_included", "")),
    ]
    return pd.DataFrame(rows, columns=["stage", "metric", "n"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["evidence_map", "review"],
        default="evidence_map",
        help="PRISMA mode: evidence_map (default) ends at core analytic set; review includes full text if available.",
    )
    parser.add_argument("--write_tikz", action="store_true", help="Write outputs/prisma_tikz.tex")
    args = parser.parse_args()

    ensure_dirs()

    _, nested = compute_prisma_counts()

    # For evidence-map reporting convenience, treat the core analytic set as the included analytic set.
    if args.mode == "evidence_map":
        core_n = nested.get("screening", {}).get("core_analytic_set", 0)
        nested["full_text"]["studies_included"] = int(core_n)

    write_json(OUTPUTS_DIR / "prisma_counts.json", nested)

    df = prisma_flow_df(nested)
    df.to_csv(OUTPUTS_DIR / "prisma_flow.csv", index=False)

    if args.write_tikz:
        tikz = prisma_tikz(nested, mode=args.mode)
        (OUTPUTS_DIR / "prisma_tikz.tex").write_text(tikz, encoding="utf-8")

    print(
        "Wrote outputs/prisma_counts.json, outputs/prisma_flow.csv"
        + (" and outputs/prisma_tikz.tex" if args.write_tikz else "")
    )


if __name__ == "__main__":
    main()

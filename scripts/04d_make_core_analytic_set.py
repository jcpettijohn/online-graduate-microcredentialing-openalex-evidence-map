"""04d_make_core_analytic_set.py

Create a manuscript-sized **core analytic set** (Top-N / Top-% ranked records)
from the title/abstract screening file.

Why this exists
--------------
For very large corpora (e.g., 10k–100k OpenAlex records), fully manual screening
is often infeasible. In seedless ML mode, this project intentionally resolves
most items as `maybe` to avoid aggressive exclusions. The result is a very large
"possible" pool.

This script turns model scores into a *ranked shortlist* that is:
- sized for analysis (e.g., top 1% or top 5%),
- optionally **stratified** across query packs / source queries, and
- fully auditable (writes CSV/JSON + a supplement-ready notes file).

Outputs
-------
- outputs/core_analytic_set.csv
- outputs/core_analytic_set_record_ids.txt
- outputs/core_analytic_set_report.json
- outputs/notes/core_analytic_set_logic.md

It also updates:
- outputs/title_abstract_screening.csv  (adds ta_core/ta_core_rank/ta_core_method)

Usage examples
--------------
Top 5% (global):
  python scripts/04d_make_core_analytic_set.py --top-pct 0.05

Top 5% stratified by source_query (recommended for multi-query OpenAlex pulls):
  python scripts/04d_make_core_analytic_set.py --top-pct 0.05 --stratify-by source_query --min-per-stratum 25

Top N with conservative ranking (mean minus 0.5*std):
  python scripts/04d_make_core_analytic_set.py --top-n 1000 --rank-metric mean_minus_std --std-weight 0.5
"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import argparse
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import OUTPUTS_DIR, now_iso, ensure_dirs, write_csv, write_json


TRUTHY = {"1", "true", "t", "yes", "y"}


def _as_float(x: Any) -> float:
    try:
        s = str(x).strip()
        if not s:
            return float("nan")
        return float(s)
    except Exception:
        return float("nan")


def _truthy(x: Any) -> bool:
    return str(x).strip().lower() in TRUTHY


def _rank_score(p: float, s: float, metric: str, std_weight: float) -> float:
    if math.isnan(p):
        return float("-inf")
    if metric == "mean":
        return p
    if metric == "lower_confidence_bound":
        # 1-sigma lower bound
        return p - s
    if metric == "mean_minus_std":
        return p - std_weight * s
    raise ValueError(f"Unknown rank metric: {metric}")


def _allocate_quotas(
    group_sizes: Dict[str, int],
    total_n: int,
    min_per: int = 0,
    max_per: Optional[int] = None,
) -> Dict[str, int]:
    """Allocate per-group quotas proportional to group size with optional min/max."""

    groups = list(group_sizes.keys())
    total = sum(group_sizes.values())
    if total == 0:
        return {g: 0 for g in groups}

    # Initial proportional allocation
    quotas = {g: int(round(total_n * (group_sizes[g] / total))) for g in groups}

    # Enforce minimums
    if min_per > 0:
        for g in groups:
            quotas[g] = max(quotas[g], min_per)

    # Enforce maximums
    if max_per is not None:
        for g in groups:
            quotas[g] = min(quotas[g], max_per)

    # Clip to availability
    for g in groups:
        quotas[g] = min(quotas[g], group_sizes[g])

    # Adjust to hit total_n exactly
    def total_q() -> int:
        return sum(quotas.values())

    # If we're short, distribute remaining capacity
    while total_q() < total_n:
        # pick group with largest remaining capacity
        candidates = [g for g in groups if quotas[g] < group_sizes[g] and (max_per is None or quotas[g] < max_per)]
        if not candidates:
            break
        # add one to the group with the most remaining items
        g_best = max(candidates, key=lambda g: (group_sizes[g] - quotas[g], group_sizes[g]))
        quotas[g_best] += 1

    # If we're over, remove from groups above min_per
    while total_q() > total_n:
        candidates = [g for g in groups if quotas[g] > 0 and quotas[g] > min_per]
        if not candidates:
            break
        # remove one from the group with largest quota
        g_worst = max(candidates, key=lambda g: quotas[g])
        quotas[g_worst] -= 1

    # Final sanity
    # If still over (because min_per forced it), trim from largest groups
    while total_q() > total_n:
        candidates = [g for g in groups if quotas[g] > 0]
        if not candidates:
            break
        g_worst = max(candidates, key=lambda g: quotas[g])
        quotas[g_worst] -= 1

    return quotas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file",
        type=str,
        default=str(OUTPUTS_DIR / "title_abstract_screening.csv"),
        help="Path to outputs/title_abstract_screening.csv",
    )
    parser.add_argument(
        "--top-pct",
        type=float,
        default=None,
        help="Select top fraction (e.g., 0.05 for 5%%). Mutually exclusive with --top-n.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Select top N records. Mutually exclusive with --top-pct.",
    )
    parser.add_argument(
        "--stratify-by",
        type=str,
        default="source_query",
        help="Optional column for stratified quotas (default: source_query). Use '' to disable.",
    )
    parser.add_argument(
        "--min-per-stratum",
        type=int,
        default=0,
        help="Guarantee at least this many items per stratum (if available).",
    )
    parser.add_argument(
        "--max-per-stratum",
        type=int,
        default=None,
        help="Cap items per stratum (if you want diversity across queries).",
    )
    parser.add_argument(
        "--rank-metric",
        choices=["mean", "lower_confidence_bound", "mean_minus_std"],
        default="mean_minus_std",
        help="How to rank items using mean score + uncertainty.",
    )
    parser.add_argument(
        "--std-weight",
        type=float,
        default=0.5,
        help="Weight for std in mean_minus_std ranking (ignored for other rank metrics).",
    )
    parser.add_argument(
        "--candidate-policy",
        choices=["not_exclude", "include_only", "include_or_maybe"],
        default="not_exclude",
        help="Which TA decisions are eligible for core selection (default: anything not explicitly excluded).",
    )
    parser.add_argument(
        "--write-notes",
        action="store_true",
        help="Write outputs/notes/core_analytic_set_logic.md",
    )
    args = parser.parse_args()

    ensure_dirs()

    if args.top_pct is None and args.top_n is None:
        # sensible default for large corpora
        args.top_pct = 0.05

    if args.top_pct is not None and args.top_n is not None:
        raise SystemExit("Choose only one of --top-pct or --top-n")

    if args.top_pct is not None and not (0.0 < float(args.top_pct) <= 1.0):
        raise SystemExit("--top-pct must be in (0,1]")

    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run scripts/03_prepare_title_abstract_screening.py first.")

    # Backup before modifying
    backup = path.with_suffix(path.suffix + f".bak_{now_iso().replace(':','').replace('+','')}")
    shutil.copy2(path, backup)

    df = pd.read_csv(path, dtype=str).fillna("")

    # Ensure required columns exist
    for c in ["ta_model_score", "ta_model_score_std", "ta_decision", "ta_core", "ta_core_rank", "ta_core_method"]:
        if c not in df.columns:
            df[c] = ""

    # Candidate pool
    dec = df["ta_decision"].astype(str).str.lower().str.strip()

    if args.candidate_policy == "include_only":
        cand_mask = dec.eq("include")
    elif args.candidate_policy == "include_or_maybe":
        cand_mask = dec.isin(["include", "maybe"])
    else:
        cand_mask = ~dec.eq("exclude")

    # Must have a model score
    score = df["ta_model_score"].map(_as_float).astype(float)
    std = df["ta_model_score_std"].map(_as_float).astype(float)

    cand_mask = cand_mask & (~score.isna())

    # Optional: drop empty-title/empty-abstract rows (often uninformative)
    if "title" in df.columns and "abstract" in df.columns:
        cand_mask = cand_mask & (df["title"].astype(str).str.strip().ne("") | df["abstract"].astype(str).str.strip().ne(""))

    cand_idx = np.where(cand_mask.to_numpy())[0].tolist()
    n_candidates = len(cand_idx)

    if n_candidates == 0:
        raise SystemExit(
            "No eligible candidates found.\n"
            "Check that scripts/04b_ml_autoscreen_title_abstract.py has populated ta_model_score,\n"
            "and that your candidate-policy isn't too restrictive."
        )

    if args.top_n is not None:
        target_n = int(args.top_n)
    else:
        target_n = int(math.ceil(float(args.top_pct) * n_candidates))

    target_n = max(1, min(target_n, n_candidates))

    # Compute rank score
    rank = np.array([
        _rank_score(float(score.iloc[i]), float(std.iloc[i]) if not math.isnan(float(std.iloc[i])) else 0.0, args.rank_metric, float(args.std_weight))
        for i in cand_idx
    ])

    # If stratification column exists and user wants it
    strat_col = (args.stratify_by or "").strip()
    stratify = bool(strat_col) and strat_col in df.columns

    selected_idx: List[int] = []
    quotas: Dict[str, int] = {}

    if stratify:
        # Build groups
        groups: Dict[str, List[int]] = defaultdict(list)
        for j, i in enumerate(cand_idx):
            g = str(df.at[i, strat_col]).strip() or "(missing)"
            groups[g].append(i)

        group_sizes = {g: len(idxs) for g, idxs in groups.items()}
        quotas = _allocate_quotas(
            group_sizes=group_sizes,
            total_n=target_n,
            min_per=int(args.min_per_stratum),
            max_per=int(args.max_per_stratum) if args.max_per_stratum is not None else None,
        )

        # Select top within each group
        for g, idxs in groups.items():
            q = int(quotas.get(g, 0))
            if q <= 0:
                continue
            # sort idxs by rank score (desc)
            idxs_sorted = sorted(idxs, key=lambda i: _rank_score(_as_float(df.at[i, "ta_model_score"]), _as_float(df.at[i, "ta_model_score_std"]), args.rank_metric, float(args.std_weight)), reverse=True)
            selected_idx.extend(idxs_sorted[:q])

        # If quotas underfill (rare), top-up globally
        if len(selected_idx) < target_n:
            remaining = [i for i in cand_idx if i not in set(selected_idx)]
            remaining_sorted = sorted(
                remaining,
                key=lambda i: _rank_score(_as_float(df.at[i, "ta_model_score"]), _as_float(df.at[i, "ta_model_score_std"]), args.rank_metric, float(args.std_weight)),
                reverse=True,
            )
            selected_idx.extend(remaining_sorted[: (target_n - len(selected_idx))])

        # If overfilled (can happen due to min-per), trim by global rank
        if len(selected_idx) > target_n:
            selected_idx = sorted(
                selected_idx,
                key=lambda i: _rank_score(_as_float(df.at[i, "ta_model_score"]), _as_float(df.at[i, "ta_model_score_std"]), args.rank_metric, float(args.std_weight)),
                reverse=True,
            )[:target_n]

    else:
        # Global top-N
        cand_sorted = [x for _, x in sorted(zip(rank.tolist(), cand_idx), key=lambda t: t[0], reverse=True)]
        selected_idx = cand_sorted[:target_n]

    selected_set = set(selected_idx)

    # Update screening file
    df["ta_core"] = ""
    df["ta_core_rank"] = ""
    df["ta_core_method"] = ""

    method_bits = []
    method_bits.append(f"top_n={target_n}")
    if args.top_pct is not None:
        method_bits.append(f"top_pct={float(args.top_pct):.3f}")
    if stratify:
        method_bits.append(f"stratify_by={strat_col}")
        if args.min_per_stratum:
            method_bits.append(f"min_per={int(args.min_per_stratum)}")
        if args.max_per_stratum is not None:
            method_bits.append(f"max_per={int(args.max_per_stratum)}")
    method_bits.append(f"rank={args.rank_metric}")
    if args.rank_metric == "mean_minus_std":
        method_bits.append(f"std_w={float(args.std_weight):.2f}")

    method = ";".join(method_bits)

    # Sort selected by rank for deterministic ranking
    selected_sorted = sorted(
        selected_idx,
        key=lambda i: _rank_score(_as_float(df.at[i, "ta_model_score"]), _as_float(df.at[i, "ta_model_score_std"]), args.rank_metric, float(args.std_weight)),
        reverse=True,
    )

    for rnk, i in enumerate(selected_sorted, start=1):
        df.at[i, "ta_core"] = "1"
        df.at[i, "ta_core_rank"] = str(rnk)
        df.at[i, "ta_core_method"] = method

    write_csv(path, df)

    # Export core set
    core = df.loc[list(selected_sorted)].copy()

    # Helpful ordering
    if "ta_core_rank" in core.columns:
        try:
            core = core.sort_values(by="ta_core_rank", key=lambda s: s.astype(int))
        except Exception:
            pass

    core_out = OUTPUTS_DIR / "core_analytic_set.csv"
    write_csv(core_out, core)

    # Record IDs only (useful for downstream join scripts)
    rid_path = OUTPUTS_DIR / "core_analytic_set_record_ids.txt"
    rid = core.get("record_id", pd.Series([], dtype=str)).astype(str).tolist()
    rid_path.write_text("\n".join([r for r in rid if r.strip()]), encoding="utf-8")

    report: Dict[str, Any] = {
        "ran_at_utc": now_iso(),
        "screening_file": str(path),
        "backup": str(backup),
        "candidate_policy": args.candidate_policy,
        "n_candidates": int(n_candidates),
        "selection": {
            "target_n": int(target_n),
            "top_pct": float(args.top_pct) if args.top_pct is not None else None,
            "top_n": int(args.top_n) if args.top_n is not None else None,
            "stratify_by": strat_col if stratify else None,
            "min_per_stratum": int(args.min_per_stratum),
            "max_per_stratum": int(args.max_per_stratum) if args.max_per_stratum is not None else None,
            "rank_metric": args.rank_metric,
            "std_weight": float(args.std_weight),
        },
        "quotas": quotas,
        "outputs": {
            "core_csv": str(core_out),
            "record_ids": str(rid_path),
        },
        "notes": "Core analytic set is a triage shortlist for deeper analysis; it is not equivalent to full systematic-review inclusion.",
    }

    report_path = OUTPUTS_DIR / "core_analytic_set_report.json"
    write_json(report_path, report)

    if args.write_notes:
        notes_dir = OUTPUTS_DIR / "notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        notes_path = notes_dir / "core_analytic_set_logic.md"
        lines: List[str] = []
        lines.append("# Core analytic set selection (auto-generated)\n\n")
        lines.append(f"Ran at (UTC): {report['ran_at_utc']}\n\n")
        lines.append("## Goal\n\n")
        lines.append(
            "For large OpenAlex-derived corpora, we created a manuscript-sized *core analytic set* "
            "by ranking records using the ML triage score (P(include)) and selecting the top fraction. "
            "This shortlist supports deeper qualitative coding / evidence mapping without requiring full manual screening of the entire corpus.\n\n"
        )
        lines.append("## Inputs\n\n")
        lines.append(f"- Screening sheet: `{path}`\n")
        lines.append("- Ranking fields: `ta_model_score` (mean) and `ta_model_score_std` (ensemble disagreement)\n\n")
        lines.append("## Candidate pool\n\n")
        lines.append(f"Candidate policy: **{args.candidate_policy}** (eligible if not explicitly excluded)\n\n")
        lines.append(f"Eligible candidates (n): **{n_candidates}**\n\n")
        lines.append("## Ranking\n\n")
        if args.rank_metric == "mean":
            lines.append("Rank metric: **mean score** (`ta_model_score`)\n\n")
        elif args.rank_metric == "lower_confidence_bound":
            lines.append("Rank metric: **lower confidence bound** (`ta_model_score - ta_model_score_std`)\n\n")
        else:
            lines.append(
                f"Rank metric: **mean minus weighted std** (`ta_model_score - {float(args.std_weight):.2f} * ta_model_score_std`)\n\n"
            )

        lines.append("## Selection size\n\n")
        if args.top_pct is not None:
            lines.append(f"Selected top fraction: **{float(args.top_pct):.1%}**\n")
        lines.append(f"Target N: **{target_n}**\n\n")

        if stratify:
            lines.append("## Stratification\n\n")
            lines.append(
                f"We allocated quotas across `{strat_col}` in proportion to each stratum's size (with optional min/max constraints).\n\n"
            )
            lines.append(f"- min_per_stratum = {int(args.min_per_stratum)}\n")
            lines.append(f"- max_per_stratum = {args.max_per_stratum if args.max_per_stratum is not None else 'None'}\n\n")
            lines.append("### Quotas by stratum\n\n")
            for g, q in sorted(quotas.items(), key=lambda t: (-t[1], t[0]))[:50]:
                lines.append(f"- {g}: {q}\n")
            if len(quotas) > 50:
                lines.append(f"- ... ({len(quotas)-50} more strata)\n")
            lines.append("\n")

        lines.append("## Outputs\n\n")
        lines.append(f"- Core set CSV: `{core_out}`\n")
        lines.append(f"- Record IDs: `{rid_path}`\n")
        lines.append(f"- JSON report: `{report_path}`\n\n")

        lines.append("## Interpretation note\n\n")
        lines.append(
            "The core analytic set is a **triage shortlist** used to enable tractable, transparent analysis in a large corpus. "
            "It should be described as an evidence-map / requirements-elicitation step rather than a definitive systematic-review inclusion set.\n"
        )

        notes_path.write_text("".join(lines), encoding="utf-8")

    print(f"Updated {path} (backup: {backup.name})")
    print(f"Selected core analytic set: {target_n} of {n_candidates} candidates")
    print(f"Wrote {core_out}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()

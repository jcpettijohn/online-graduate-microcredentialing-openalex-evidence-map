"""09_generate_manuscript_artifacts.py

Generate manuscript-ready tables and figures from the micro-credential evidence-map pipeline outputs.

This script is intentionally lightweight and auditable. It reads the pipeline CSV/JSON
artifacts and writes:

- LaTeX \\input{}-able tables (outputs/table_*.tex)
- PDF figures (outputs/fig_*.pdf)
- A small machine-readable summary (outputs/manuscript_artifacts_summary.json)

Inputs (expected)
-----------------
- data/processed/records_deduped.csv
- outputs/core_analytic_set.csv
- outputs/prisma_counts.json
- outputs/ml_title_abstract_report.json (optional, for screening counts)
- outputs/core_analytic_set_report.json (optional, for Top-% / Top-N labels)
- outputs/theme_topics.csv (optional, for theme table)

Outputs
-------
- outputs/table_corpus_overview.tex
- outputs/table_core_by_query.tex
- outputs/table_core_by_year.tex
- outputs/table_evidence_map_2x2.tex
- outputs/table_theme_topics.tex (if theme_topics.csv exists)
- outputs/table_top_venues.tex
- outputs/fig_publications_by_year.pdf
- outputs/fig_core_by_query.pdf
- outputs/fig_evidence_map_2x2.pdf
- outputs/evidence_map_typology.csv
- outputs/manuscript_artifacts_summary.json

"""

# Reviewed/updated for micro-credential manuscript artifacts: 2026-01-23

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from utils import (
    OUTPUTS_DIR,
    PROCESSED_DIR,
    clean_whitespace,
    ensure_dirs,
    load_config,
    write_csv,
    write_json,
)


# -----------------------------
# Helpers
# -----------------------------


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _latex_escape(s: Any) -> str:
    """Escape LaTeX special characters in text."""
    if s is None:
        return ""
    s = str(s)
    # Order matters: backslash first
    s = s.replace("\\", "\\textbackslash{}")
    s = s.replace("&", "\\&")
    s = s.replace("%", "\\%")
    s = s.replace("$", "\\$")
    s = s.replace("#", "\\#")
    s = s.replace("_", "\\_")
    s = s.replace("{", "\\{")
    s = s.replace("}", "\\}")
    s = s.replace("~", "\\textasciitilde{}")
    s = s.replace("^", "\\textasciicircum{}")
    return s


def _write_latex_table(
    path: Path,
    headers: List[str],
    rows: List[List[str]],
    caption: str,
    label: str,
    colspec: str,
) -> None:
    """Write a standalone LaTeX table environment for \\input{} use."""
    header_line = " & ".join(_latex_escape(h) for h in headers) + r" \\"
    body_lines = [" & ".join(_latex_escape(c) for c in r) + r" \\" for r in rows]
    out = "\n".join(
        [
            r"\begin{table}[ht]",
            r"\centering",
            rf"\caption{{{_latex_escape(caption)}}}",
            rf"\label{{{_latex_escape(label)}}}",
            rf"\begin{{tabular}}{{{colspec}}}",
            r"\toprule",
            header_line,
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text(out, encoding="utf-8")


def _wrap(s: str, width: int = 34) -> str:
    s = clean_whitespace(s)
    if not s:
        return ""
    return "\n".join(textwrap.wrap(s, width=width, break_long_words=False))


def _build_query_pack_map() -> Dict[str, str]:
    """Map OpenAlex query strings -> pack name using config.yaml, if present."""
    cfg = load_config()
    packs = (cfg.get("openalex", {}) or {}).get("query_packs", {}) or {}
    out: Dict[str, str] = {}
    for pack_name, queries in packs.items():
        if isinstance(queries, (list, tuple)):
            for q in queries:
                q_s = clean_whitespace(q)
                if q_s:
                    out[q_s] = str(pack_name)
    return out


def _pack_short(pack_name: str) -> str:
    p = pack_name.lower()
    if "recent" in p:
        return "Pack A"
    if "baseline" in p or "ecosystem" in p:
        return "Pack B"
    return pack_name


def _shorten_query(q: str) -> str:
    """Compact a query string for axis labels (does not need to be reversible)."""
    s = clean_whitespace(q).lower()

    # Phrase-level replacements (longest first)
    repl: List[Tuple[str, str]] = [
        ("higher education", "HE"),
        ("micro-credential", "microcred"),
        ("microcredential", "microcred"),
        ("microcredentials", "microcreds"),
        ("digital credentials", "digital creds"),
        ("digital credential", "digital cred"),
        ("stackable credentials", "stackable creds"),
        ("stackable credential", "stackable cred"),
        ("quality assurance", "QA"),
        ("credential interoperability", "credential interop"),
        ("credit recognition", "credit recog"),
        ("competency based", "CBE"),
        ("lifelong learning", "lifelong"),
        ("postgraduate", "postgrad"),
        ("university", "uni"),
    ]
    for a, b in repl:
        s = s.replace(a, b)

    # Remove some frequent fillers
    for w in ["the", "and", "of"]:
        s = f" {s} ".replace(f" {w} ", " ").strip()

    s = " ".join(s.split())
    return s


# -----------------------------
# Plots
# -----------------------------


def _plot_publications_by_year(
    dedup: pd.DataFrame,
    core: pd.DataFrame,
    outpath: Path,
    core_name: str = "Core analytic set",
) -> None:
    """Line chart of publications by year.

    If the analytic set equals the full deduplicated corpus (i.e., the two
    series are identical), we plot a single line to avoid an unreadable
    "double line" and update the title accordingly.
    """
    dedup_y = pd.to_numeric(dedup.get("year", pd.Series(dtype="float")), errors="coerce")
    core_y = pd.to_numeric(core.get("year", pd.Series(dtype="float")), errors="coerce")

    years = sorted(set(dedup_y.dropna().astype(int).tolist() + core_y.dropna().astype(int).tolist()))
    if not years:
        return
    ymin, ymax = min(years), max(years)
    yr_index = list(range(ymin, ymax + 1))

    d_counts = dedup_y.value_counts().to_dict()
    c_counts = core_y.value_counts().to_dict()
    d_series = [int(d_counts.get(y, 0)) for y in yr_index]
    c_series = [int(c_counts.get(y, 0)) for y in yr_index]

    same = d_series == c_series

    plt.figure(figsize=(6.5, 3.2))
    if same:
        plt.plot(yr_index, d_series, marker="o")
        plt.title("Publications by year (analytic set)")
    else:
        plt.plot(yr_index, d_series, marker="o", label="Deduplicated corpus")
        plt.plot(yr_index, c_series, marker="o", label=core_name)
        plt.title("Publications by year (deduplicated corpus vs analytic set)")
        plt.legend()

    plt.xlabel("Publication year")
    plt.ylabel("Number of records")
    plt.xticks(yr_index, rotation=45)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def _plot_core_by_query(core_by_query: pd.Series, query_to_pack: Dict[str, str], outpath: Path, set_name: str = "Core analytic set") -> None:
    """Horizontal bar chart with wrapped labels to avoid cropping."""
    if core_by_query.empty:
        return

    # Build labels
    labels: List[str] = []
    values: List[int] = []
    for q, n in core_by_query.items():
        pack = _pack_short(query_to_pack.get(str(q), ""))
        short_q = _shorten_query(str(q))
        label = f"{pack}: {short_q}" if pack else short_q
        labels.append(_wrap(label, width=42))
        values.append(int(n))

    # Sort by value then label
    df_plot = pd.DataFrame({"label": labels, "n": values}).sort_values(by=["n", "label"], ascending=[True, True])

    # Dynamic height
    h = max(3.2, 0.34 * len(df_plot))
    fig, ax = plt.subplots(figsize=(7.8, h))
    ax.barh(df_plot["label"], df_plot["n"])
    ax.set_xlabel(f"Number of records in {set_name.lower()}")
    ax.set_title(f"{set_name} distribution by OpenAlex query stratum")

    # Annotate counts at bar ends
    xmax = max(df_plot["n"].max(), 1)
    ax.set_xlim(0, xmax * 1.15)
    for i, v in enumerate(df_plot["n"].tolist()):
        ax.text(v + xmax * 0.02, i, str(v), va="center", fontsize=9)

    fig.tight_layout()
    plt.savefig(outpath)
    plt.close(fig)


# -----------------------------
# Evidence-map typology (heuristic)
# -----------------------------


def _assign_emap_quadrant(title: str, abstract: str) -> Tuple[str, str]:
    """Assign a record to a heuristic 2×2 typology:
    Purpose: learning-first vs signal-first
    Structure: standalone vs stackable
    """
    text = f"{title} {abstract}".lower()

    # Purpose cues
    learning_terms = [
        "learning outcomes",
        "curriculum",
        "assessment",
        "pedagogy",
        "instruction",
        "course",
        "capstone",
        "competency",
        "mastery",
        "feedback",
        "teaching",
        "student learning",
    ]
    signal_terms = [
        "employability",
        "employer",
        "workforce",
        "labor market",
        "labour market",
        "skills signaling",
        "signalling",
        "credential signal",
        "recognition",
        "hiring",
        "career",
        "industry",
    ]

    # Structure cues
    stackable_terms = [
        "stackable",
        "stackability",
        "pathway",
        "articulation",
        "credit",
        "credit-bearing",
        "credit transfer",
        "degree pathway",
        "qualification framework",
        "credential framework",
    ]
    standalone_terms = [
        "badge",
        "digital badge",
        "open badge",
        "short course",
        "professional certificate",
        "non-credit",
        "noncredit",
    ]

    def hits(terms: Iterable[str]) -> int:
        return sum(1 for t in terms if t in text)

    purpose = "learning-first" if hits(learning_terms) >= hits(signal_terms) else "signal-first"
    structure = "stackable" if hits(stackable_terms) >= hits(standalone_terms) else "standalone"
    return purpose, structure


def _plot_emap_2x2(quad_counts: Dict[Tuple[str, str], int], outpath: Path, set_name: str = "Core analytic set") -> None:
    """Plot the heuristic 2×2 evidence-map typology with readable labels.

    The previous version of this figure was intentionally compact, but the
    in-quadrant labels can collide with the axis labels when rendered in a
    manuscript at ~70% linewidth. This implementation:

    - allocates more margin for row/column labels
    - wraps the quadrant label onto multiple lines
    - uses a larger canvas so text does not crowd the boxes
    """

    # Arrange matrix
    # y: standalone (bottom) -> stackable (top)
    # x: learning-first (left) -> signal-first (right)
    grid = {
        ("learning-first", "standalone"): quad_counts.get(("learning-first", "standalone"), 0),
        ("signal-first", "standalone"): quad_counts.get(("signal-first", "standalone"), 0),
        ("learning-first", "stackable"): quad_counts.get(("learning-first", "stackable"), 0),
        ("signal-first", "stackable"): quad_counts.get(("signal-first", "stackable"), 0),
    }

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.set_axis_off()

    # Layout (axes-fraction coordinates). Leave extra room on the left for the
    # rotated y-axis labels and at the top for the title + column labels.
    left = 0.18
    bottom = 0.12
    box_w = 0.34
    box_h = 0.34
    gap_x = 0.06
    gap_y = 0.08

    x_left = left
    x_right = left + box_w + gap_x
    y_bottom = bottom
    y_top = bottom + box_h + gap_y

    boxes = {
        ("learning-first", "stackable"): (x_left, y_top),
        ("signal-first", "stackable"): (x_right, y_top),
        ("learning-first", "standalone"): (x_left, y_bottom),
        ("signal-first", "standalone"): (x_right, y_bottom),
    }

    def _cap(s: str) -> str:
        return s[:1].upper() + s[1:] if s else s

    for (p, s), (x, y) in boxes.items():
        rect = plt.Rectangle(
            (x, y),
            box_w,
            box_h,
            fill=False,
            linewidth=1.4,
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.add_patch(rect)

        n = int(grid.get((p, s), 0))
        # Wrap so the long quadrant name doesn't run into the box boundary.
        label = f"{_cap(p)} ×\n{_cap(s)}\n(n={n})"
        ax.text(
            x + box_w / 2,
            y + box_h / 2,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=12,
        )

    # Column labels (above the top row of boxes, below the title)
    ax.text(
        x_left + box_w / 2,
        y_top + box_h + 0.03,
        "Learning-first",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=12,
    )
    ax.text(
        x_right + box_w / 2,
        y_top + box_h + 0.03,
        "Signal-first",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=12,
    )

    # Row labels (to the left of the boxes; keep clear of in-box text)
    ax.text(
        left - 0.08,
        y_top + box_h / 2,
        "Stackable",
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation=90,
        fontsize=12,
    )
    ax.text(
        left - 0.08,
        y_bottom + box_h / 2,
        "Standalone",
        transform=ax.transAxes,
        ha="center",
        va="center",
        rotation=90,
        fontsize=12,
    )

    # Title (suptitle so it never collides with the axes-fraction labels)
    fig.suptitle(f"Heuristic evidence-map typology ({set_name.lower()})", y=0.98, fontsize=14)

    # Save with a tight bounding box so labels are never cropped.
    fig.savefig(outpath, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_n_venues", type=int, default=10, help="Top-N venues to tabulate (core set).")
    parser.add_argument("--max_terms_in_theme_table", type=int, default=12, help="Max terms to show per theme (default: 12).")
    args = parser.parse_args()

    ensure_dirs()

    dedup = pd.read_csv(PROCESSED_DIR / "records_deduped.csv")
    core = pd.read_csv(OUTPUTS_DIR / "core_analytic_set.csv", dtype=str).fillna("")

    # Load counts / reports if present
    prisma = _read_json(OUTPUTS_DIR / "prisma_counts.json")
    ml = _read_json(OUTPUTS_DIR / "ml_title_abstract_report.json")
    core_sel = _read_json(OUTPUTS_DIR / "core_analytic_set_report.json")

    # Derive key counts for overview table
    n_ident = prisma.get("identification", {}).get("records_identified_total", "")
    n_dedup = prisma.get("deduplication", {}).get("records_after_duplicates_removed", "")
    n_dup_rm = prisma.get("deduplication", {}).get("duplicates_removed", "")

    n_screened = prisma.get("screening", {}).get("records_screened_title_abstract", "")
    n_ta_excl = prisma.get("screening", {}).get("records_excluded_title_abstract", "")

    n_auto_exc = ml.get("autoscreening", {}).get("n_auto_excluded", "")
    n_auto_inc = ml.get("autoscreening", {}).get("n_auto_included", "")
    n_unc = ml.get("autoscreening", {}).get("n_uncertain", "")

    # Core selection label (Top-% / Top-N)
    sel = core_sel.get("selection", {}) if isinstance(core_sel, dict) else {}
    top_pct = sel.get("top_pct")
    top_n = sel.get("top_n") or sel.get("target_n")
    top_label_bits: List[str] = []
    if top_pct is not None and str(top_pct) != "":
        try:
            top_label_bits.append(f"Top-{float(top_pct)*100:.0f}%")
        except Exception:
            top_label_bits.append(f"Top-{top_pct}")
    if top_n not in ("", None):
        top_label_bits.append(f"n={top_n}")
    top_label = " / ".join(top_label_bits) if top_label_bits else "Core set"

    n_core = prisma.get("screening", {}).get("core_analytic_set", "") or str(len(core))
    # Detect when the "core analytic set" is actually the full screened corpus (i.e., no shortlist).
    def _as_int(x: Any, default: int = 0) -> int:
        try:
            if x is None:
                return default
            s = str(x).strip()
            if s == "":
                return default
            return int(float(s))
        except Exception:
            return default
    
    n_screened_i = _as_int(n_screened, default=_as_int(n_dedup))
    # Prefer ML-reported auto-excludes; fall back to PRISMA TA excludes if present
    n_excl_i = _as_int(n_auto_exc, default=_as_int(n_ta_excl))
    n_kept_i = max(n_screened_i - n_excl_i, 0)
    n_core_i = _as_int(n_core)
    
    all_records_mode = (n_kept_i > 0 and n_core_i >= n_kept_i)
    
    set_name = "Analytic set" if all_records_mode else "Core analytic set"
    set_name_short = "Analytic set" if all_records_mode else "Core set"


    overview_rows = [
        ["Records retrieved (OpenAlex)", str(n_ident)],
        ["Records after deduplication", str(n_dedup)],
        ["Duplicates removed", str(n_dup_rm)],
        ["Records screened (title/abstract)", str(n_screened)],
        ["Auto-excluded at title/abstract", str(n_auto_exc)],
        ["Auto-included at title/abstract", str(n_auto_inc)],
        ["Remaining (uncertain / candidate pool)", str(n_unc)],
        [f"{set_name} (all records retained)" if all_records_mode else f"{set_name} ({top_label} shortlist)", str(n_core)],
    ]
    _write_latex_table(
        OUTPUTS_DIR / "table_corpus_overview.tex",
        headers=["Stage", "n"],
        rows=overview_rows,
        caption="Corpus construction and machine-assisted annotation overview." if all_records_mode else "Corpus construction and machine-assisted triage overview.",
        label="tab:corpus-overview",
        colspec="p{0.74\\linewidth}r",
    )

    # Core by query + year
    core["year_num"] = pd.to_numeric(core.get("year", pd.Series(dtype="float")), errors="coerce")
    core_by_year = core["year_num"].dropna().astype(int).value_counts().sort_index()

    if "source_query" in core.columns:
        core["source_query_clean"] = core["source_query"].apply(clean_whitespace)
        core_by_query = core["source_query_clean"].value_counts().sort_values(ascending=False)
    else:
        core_by_query = pd.Series(dtype=int)

    query_to_pack = _build_query_pack_map()

    # Table: core by query (transparency)
    if not core_by_query.empty:
        q_rows = []
        for q, n in core_by_query.items():
            pack = _pack_short(query_to_pack.get(str(q), ""))
            q_rows.append([f"{pack}: {q}" if pack else str(q), str(int(n))])
        _write_latex_table(
            OUTPUTS_DIR / "table_core_by_query.tex",
            headers=["Query stratum", f"{set_name_short} n"],
            rows=q_rows,
            caption="Analytic set distribution by OpenAlex query stratum." if all_records_mode else "Core analytic set distribution by OpenAlex query stratum (stratified selection).",
            label="tab:core-by-query",
            colspec="p{0.76\\linewidth}r",
        )

    # Table: core by year
    yr_rows = [[str(y), str(int(n))] for y, n in core_by_year.items()]
    _write_latex_table(
        OUTPUTS_DIR / "table_core_by_year.tex",
        headers=["Year", f"{set_name_short} n"],
        rows=yr_rows,
        caption="Analytic set distribution by publication year." if all_records_mode else "Core analytic set distribution by publication year.",
        label="tab:core-by-year",
        colspec="lr",
    )

    # Figure: publications by year
    _plot_publications_by_year(dedup, core, OUTPUTS_DIR / "fig_publications_by_year.pdf", core_name=set_name)

    # Figure: core by query
    if not core_by_query.empty:
        _plot_core_by_query(core_by_query, query_to_pack, OUTPUTS_DIR / "fig_core_by_query.pdf", set_name=set_name)

    # Evidence-map typology (heuristic)
    typ_rows = []
    quad_counts: Dict[Tuple[str, str], int] = {
        ("learning-first", "standalone"): 0,
        ("signal-first", "standalone"): 0,
        ("learning-first", "stackable"): 0,
        ("signal-first", "stackable"): 0,
    }

    for _, r in core.iterrows():
        title = clean_whitespace(r.get("title", ""))
        abstract = clean_whitespace(r.get("abstract", ""))
        purpose, structure = _assign_emap_quadrant(title, abstract)
        quad_counts[(purpose, structure)] = quad_counts.get((purpose, structure), 0) + 1
        typ_rows.append(
            {
                "record_id": r.get("record_id", ""),
                "purpose": purpose,
                "structure": structure,
                "emap_quadrant": f"{purpose} × {structure}",
                "model_score": r.get("ta_score_cons", ""),
                "title": title,
            }
        )

    write_csv(OUTPUTS_DIR / "evidence_map_typology.csv", pd.DataFrame(typ_rows))

    quad_table_rows = [
        ["Learning-first × Standalone", str(quad_counts[("learning-first", "standalone")])],
        ["Signal-first × Standalone", str(quad_counts[("signal-first", "standalone")])],
        ["Learning-first × Stackable", str(quad_counts[("learning-first", "stackable")])],
        ["Signal-first × Stackable", str(quad_counts[("signal-first", "stackable")])],
    ]
    _write_latex_table(
        OUTPUTS_DIR / "table_evidence_map_2x2.tex",
        headers=["Quadrant", f"{set_name_short} n"],
        rows=quad_table_rows,
        caption="Heuristic evidence-map typology for the analytic set (keyword-based classification)." if all_records_mode else "Heuristic evidence-map typology for the core analytic set (keyword-based classification).",
        label="tab:emap-2x2",
        colspec="p{0.78\\linewidth}r",
    )
    _plot_emap_2x2(quad_counts, OUTPUTS_DIR / "fig_evidence_map_2x2.pdf", set_name=set_name)

    # Theme table (if present)
    theme_path = OUTPUTS_DIR / "theme_topics.csv"
    if theme_path.exists():
        tdf = pd.read_csv(theme_path)
        n_total = int(tdf["n_records"].sum()) if "n_records" in tdf.columns else int(len(core))

        # Provisional (auto) labels to make manuscript tables readable.
        # These can/should be refined during qualitative coding.
        THEME_LABELS = {
            0: "Credential ecology & career skills",
            1: "Open online learning & MOOCs",
            2: "Digital badges & learner motivation",
            3: "Information/digital literacy microcredentials",
            4: "MOOC-based short courses & language/service learning",
            5: "Lifelong learning & employer recognition",
            6: "Open badges & open education",
            7: "Digital transformation & management skills",
            8: "Quality assurance, assessment & competencies",
            9: "Remote laboratories & STEM learning",
            10: "Higher education access & engineering education",
            11: "Recognition of informal learning",
        }

        rows = []
        for _, rr in tdf.iterrows():
            tid = int(rr.get("theme_id"))
            label = THEME_LABELS.get(tid, "")
            n_r = int(rr.get("n_records"))
            pct = (n_r / n_total * 100.0) if n_total else 0.0
            terms = clean_whitespace(rr.get("top_terms", ""))
            # keep terms from ballooning
            if args.max_terms_in_theme_table and terms:
                parts = [p.strip() for p in terms.split(";") if p.strip()]
                parts = parts[: int(args.max_terms_in_theme_table)]
                terms = "; ".join(parts)
            rows.append([f"Theme {tid}", label, str(n_r), f"{pct:.1f}", terms])

        _write_latex_table(
            OUTPUTS_DIR / "table_theme_topics.tex",
            headers=["Theme", "Provisional label", "n", "Share (%)", "Top terms (auto)"],
            rows=rows,
            caption="Candidate themes from topic modeling of the core analytic set (auto-generated; labels are provisional until finalized through qualitative coding).",
            label="tab:theme-topics",
            colspec="p{0.10\linewidth}p{0.22\linewidth}rrp{0.40\linewidth}",
        )

    # Top venues (core)
    venues = core.get("publication", pd.Series(dtype=str)).replace({"": ""}).apply(clean_whitespace)
    venues = venues.replace({"": "(missing)"}).fillna("(missing)")
    top = venues.value_counts().head(int(args.top_n_venues))
    v_rows = [[v, str(int(n))] for v, n in top.items()]
    _write_latex_table(
        OUTPUTS_DIR / "table_top_venues.tex",
        headers=["Venue", f"{set_name_short} n"],
        rows=v_rows,
        caption=f"Top {args.top_n_venues} publication venues in the core analytic set (by record count).",
        label="tab:top-venues",
        colspec="p{0.76\\linewidth}r",
    )

    # Summary JSON
    summary = {
        "n_deduped": int(len(dedup)),
        "n_core": int(len(core)),
        "core_by_year": core_by_year.astype(int).to_dict(),
        "core_by_query": core_by_query.astype(int).to_dict() if not core_by_query.empty else {},
        "emap_2x2": {
            "learningfirst_standalone": quad_counts[("learning-first", "standalone")],
            "signalfirst_standalone": quad_counts[("signal-first", "standalone")],
            "learningfirst_stackable": quad_counts[("learning-first", "stackable")],
            "signalfirst_stackable": quad_counts[("signal-first", "stackable")],
        },
    }
    write_json(OUTPUTS_DIR / "manuscript_artifacts_summary.json", summary)

    # Notes
    note = OUTPUTS_DIR / "notes" / "manuscript_artifacts.md"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(
        "\n".join(
            [
                "# Manuscript artifacts generated by scripts/09_generate_manuscript_artifacts.py",
                "",
                "## What was generated",
                "- LaTeX tables: `outputs/table_*.tex`",
                "- Figures: `outputs/fig_*.pdf`",
                "- Record-level typology: `outputs/evidence_map_typology.csv`",
                "- Summary JSON: `outputs/manuscript_artifacts_summary.json`",
                "",
                "## Heuristic evidence-map typology",
                "The 2×2 typology is assigned using transparent keyword lists in this script.",
                "It is intended as a reusable *landscape summary* rather than a definitive taxonomy.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print("Wrote manuscript artifacts to outputs/: tables (.tex), figures (.pdf), and notes.")


if __name__ == "__main__":
    main()

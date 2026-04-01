#!/usr/bin/env python3
"""Generate a validated, conservative heuristic typology for the analytic set.

This script replaces the earlier always-assigned 2x2 typology with a more
conservative implementation motivated by the manuscript's validation audit:
1) records must be typology-eligible (credential/certificate language + higher-
   education context) before any quadrant is attempted;
2) ties or no-cue cases on either axis are left unclassified rather than forced
   into learning-first/stackable defaults.

Outputs
-------
- outputs/evidence_map_typology.csv
- outputs/table_evidence_map_2x2.tex
- outputs/fig_evidence_map_2x2.pdf
- outputs/fig_evidence_map_2x2.png
- outputs/typology_refinement_report.md
- outputs/typology_refinement_summary.json
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import json

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"

ELIGIBILITY_TERMS = [
    "micro-credential",
    "micro-credentials",
    "microcredential",
    "microcredentials",
    "micro credential",
    "micro credentials",
    "digital badge",
    "digital badges",
    "open badge",
    "open badges",
    "digital credential",
    "digital credentials",
    "credentialing",
    "badging",
    "microcredentialing",
    "micro-credentialing",
    "micromaster",
    "micromasters",
    "micro master",
    "micro masters",
    "micro-master",
    "professional certificate",
    "short course",
    "short courses",
    "nanodegree",
    "nano degree",
    "certificate",
    "certificates",
]

LEARNING_TERMS = [
    "learning outcomes",
    "curriculum",
    "assessment",
    "pedagogy",
    "instruction",
    "instructional",
    "course",
    "courses",
    "capstone",
    "competency",
    "competencies",
    "mastery",
    "feedback",
    "teaching",
    "student learning",
    "student",
    "students",
    "learner",
    "learners",
    "motivation",
    "engagement",
    "faculty development",
    "professional development",
    "workshop",
    "seminar",
    "online learning",
    "distance education",
    "educator preparation",
    "training",
]

SIGNAL_TERMS = [
    "employability",
    "employer",
    "employers",
    "workforce",
    "labor market",
    "labour market",
    "signaling",
    "signalling",
    "signal",
    "credential signal",
    "recognition",
    "recognise",
    "recognize",
    "hiring",
    "career",
    "careers",
    "industry",
    "credential value",
    "value",
    "verification",
    "verifiable",
    "metadata",
    "interoperability",
    "wallet",
    "registry",
    "blockchain",
    "portable",
    "portability",
    "reputation",
    "showcase",
    "job",
    "jobs",
    "recruiter",
    "recruitment",
    "issuer",
    "issuers",
    "earner",
    "earners",
]

STACKABLE_TERMS = [
    "stackable",
    "stackability",
    "pathway",
    "pathways",
    "articulation",
    "credit",
    "credit-bearing",
    "credit transfer",
    "degree pathway",
    "qualification framework",
    "credential framework",
    "program",
    "programme",
    "curriculum",
    "degree",
    "qualification",
    "ecosystem",
    "lifelong learning",
    "institutional",
    "integration",
    "integrating",
    "embedded",
    "portfolio",
    "journey",
    "ladder",
    "sequence",
    "micro pathway",
]

STANDALONE_TERMS = [
    "badge",
    "badges",
    "digital badge",
    "digital badges",
    "open badge",
    "open badges",
    "short course",
    "short courses",
    "professional certificate",
    "non-credit",
    "noncredit",
    "workshop",
    "workshops",
    "seminar",
    "seminars",
    "mooc",
    "moocs",
    "bootcamp",
    "bootcamps",
    "professional development",
]


def count_hits(text: str, terms: Iterable[str]) -> int:
    return sum(text.count(term) for term in terms)


def classify_record(text: str) -> tuple[int, int, int, int, str, str, str | None]:
    learning_hits = count_hits(text, LEARNING_TERMS)
    signal_hits = count_hits(text, SIGNAL_TERMS)
    stack_hits = count_hits(text, STACKABLE_TERMS)
    standalone_hits = count_hits(text, STANDALONE_TERMS)

    if learning_hits == 0 and signal_hits == 0:
        purpose = "unclear"
    elif learning_hits == signal_hits:
        purpose = "mixed"
    elif learning_hits > signal_hits:
        purpose = "learning-first"
    else:
        purpose = "signal-first"

    if stack_hits == 0 and standalone_hits == 0:
        structure = "unclear"
    elif stack_hits == standalone_hits:
        structure = "mixed"
    elif stack_hits > standalone_hits:
        structure = "stackable"
    else:
        structure = "standalone"

    quadrant = None
    if purpose in {"learning-first", "signal-first"} and structure in {"stackable", "standalone"}:
        quadrant = f"{purpose} × {structure}"

    return learning_hits, signal_hits, stack_hits, standalone_hits, purpose, structure, quadrant


def write_table(path: Path, counts: pd.Series, eligible_n: int, unclassified_n: int) -> None:
    rows = [
        ("Learning-first × Standalone", int(counts.get("learning-first × standalone", 0))),
        ("Signal-first × Standalone", int(counts.get("signal-first × standalone", 0))),
        ("Learning-first × Stackable", int(counts.get("learning-first × stackable", 0))),
        ("Signal-first × Stackable", int(counts.get("signal-first × stackable", 0))),
        ("Unclassified / mixed (eligible but not assigned)", int(unclassified_n)),
    ]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        rf"\caption{{Validated heuristic evidence-map typology for the typology-eligible subset ($n={eligible_n}$).}}",
        r"\label{tab:emap-2x2}",
        r"\begin{tabular}{p{0.70\linewidth}r}",
        r"\toprule",
        r"Quadrant & Typology-eligible subset $n$ \\",
        r"\midrule",
    ]
    for label, n in rows:
        lines.append(f"{label} & {n} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_2x2(counts: pd.Series, out_pdf: Path, out_png: Path) -> None:
    quad_counts = {
        ("learning-first", "stackable"): int(counts.get("learning-first × stackable", 0)),
        ("signal-first", "stackable"): int(counts.get("signal-first × stackable", 0)),
        ("learning-first", "standalone"): int(counts.get("learning-first × standalone", 0)),
        ("signal-first", "standalone"): int(counts.get("signal-first × standalone", 0)),
    }

    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.axis("off")

    # quadrant boxes
    for x in [0, 1]:
        for y in [0, 1]:
            rect = plt.Rectangle((x, y), 1, 1, fill=False, linewidth=1.4, edgecolor="black")
            ax.add_patch(rect)

    ax.text(0.5, 2.05, "Learning-first", ha="center", va="bottom", fontsize=12)
    ax.text(1.5, 2.05, "Signal-first", ha="center", va="bottom", fontsize=12)
    ax.text(-0.08, 1.5, "Stackable", ha="right", va="center", rotation=90, fontsize=12)
    ax.text(-0.08, 0.5, "Standalone", ha="right", va="center", rotation=90, fontsize=12)

    labels = {
        ("learning-first", "stackable"): "Learning-first ×\nStackable",
        ("signal-first", "stackable"): "Signal-first ×\nStackable",
        ("learning-first", "standalone"): "Learning-first ×\nStandalone",
        ("signal-first", "standalone"): "Signal-first ×\nStandalone",
    }
    positions = {
        ("learning-first", "stackable"): (0.5, 1.5),
        ("signal-first", "stackable"): (1.5, 1.5),
        ("learning-first", "standalone"): (0.5, 0.5),
        ("signal-first", "standalone"): (1.5, 0.5),
    }
    for key, pos in positions.items():
        ax.text(
            pos[0],
            pos[1],
            f"{labels[key]}\n(n={quad_counts[key]})",
            ha="center",
            va="center",
            fontsize=11,
        )

    fig.suptitle("Validated evidence-map typology (classifiable subset)", y=0.98, fontsize=14)
    fig.tight_layout(rect=(0.04, 0.02, 0.98, 0.95))
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(OUTPUTS / "core_analytic_set.csv")
    df["title"] = df["title"].fillna("")
    df["abstract"] = df["abstract"].fillna("")
    df["text"] = (df["title"] + " " + df["abstract"]).str.lower()
    df["has_credential_gate"] = df["text"].apply(lambda txt: any(term in txt for term in ELIGIBILITY_TERMS))
    df["typology_eligible"] = df["has_credential_gate"] & (df["ws_has_he_context"].fillna(0).astype(int) == 1)

    classified = df["text"].apply(classify_record)
    cols = [
        "learning_hits",
        "signal_hits",
        "stackable_hits",
        "standalone_hits",
        "purpose",
        "structure",
        "emap_quadrant",
    ]
    df[cols] = pd.DataFrame(classified.tolist(), index=df.index)

    # non-eligible records are explicitly left outside the typology
    df.loc[~df["typology_eligible"], ["purpose", "structure", "emap_quadrant"]] = [None, None, None]

    out_cols = [
        "record_id",
        "title",
        "year",
        "publication",
        "source_query",
        "typology_eligible",
        "learning_hits",
        "signal_hits",
        "stackable_hits",
        "standalone_hits",
        "purpose",
        "structure",
        "emap_quadrant",
    ]
    df[out_cols].to_csv(OUTPUTS / "evidence_map_typology.csv", index=False)

    eligible = df[df["typology_eligible"]].copy()
    classifiable = eligible[eligible["emap_quadrant"].notna()].copy()
    counts = classifiable["emap_quadrant"].value_counts()
    eligible_n = int(len(eligible))
    classifiable_n = int(len(classifiable))
    unclassified_n = int(eligible_n - classifiable_n)

    write_table(OUTPUTS / "table_evidence_map_2x2.tex", counts, eligible_n, unclassified_n)
    plot_2x2(counts, OUTPUTS / "fig_evidence_map_2x2.pdf", OUTPUTS / "fig_evidence_map_2x2.png")

    summary = {
        "analytic_set_n": int(len(df)),
        "typology_eligible_n": eligible_n,
        "typology_classifiable_n": classifiable_n,
        "typology_unclassified_n": unclassified_n,
        "classifiable_share_of_analytic_set": round(classifiable_n / len(df), 4) if len(df) else None,
        "counts": {k: int(v) for k, v in counts.to_dict().items()},
    }
    (OUTPUTS / "typology_refinement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_lines = [
        "# Validated typology refinement summary",
        "",
        f"- Analytic set: {len(df)} records",
        f"- Typology-eligible subset: {eligible_n} records",
        f"- Classifiable subset: {classifiable_n} records",
        f"- Eligible but unclassified (mixed/no directional dominance): {unclassified_n} records",
        "",
        "Quadrant counts among classifiable records:",
    ]
    for quad, n in counts.items():
        report_lines.append(f"- {quad}: {int(n)}")
    report_lines += [
        "",
        "Operational changes relative to the earlier always-assigned version:",
        "1. A record must contain explicit credential/certificate language and higher-education context to be typology-eligible.",
        "2. Purpose and structure ties are left unclassified rather than defaulted to learning-first/stackable.",
        "3. Records with no directional cues on either axis are also left unclassified.",
    ]
    (OUTPUTS / "typology_refinement_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

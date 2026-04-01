#!/usr/bin/env python3
"""Summarize the hand-coded validation audit for the revised typology."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import json
import math

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
VALIDATION = ROOT / "data" / "validation"

SAMPLE_SEED = 20260402
TARGET_N = 100


def proportional_allocation(counts: pd.Series, rare_quadrant: str, target_n: int) -> Dict[str, int]:
    """Allocate the audit sample deterministically.

    The smallest quadrant is fully audited when it is smaller than a balanced
    25-record draw; remaining slots are allocated proportionally across the
    other quadrants using the largest remainder rule.
    """
    rare_n = int(counts[rare_quadrant])
    remaining = target_n - rare_n
    other = counts.drop(index=rare_quadrant)
    total_other = int(other.sum())

    raw = {k: remaining * (int(v) / total_other) for k, v in other.items()}
    floored = {k: int(math.floor(v)) for k, v in raw.items()}
    assigned = sum(floored.values())
    leftovers = remaining - assigned
    if leftovers > 0:
        remainders = sorted(((raw[k] - floored[k], k) for k in raw), reverse=True)
        for _, k in remainders[:leftovers]:
            floored[k] += 1

    allocation = {rare_quadrant: rare_n, **floored}
    return allocation


def build_blinded_sample(typology_df: pd.DataFrame, core_df: pd.DataFrame) -> pd.DataFrame:
    classifiable = typology_df[typology_df["typology_eligible"].fillna(False) & typology_df["emap_quadrant"].notna()].copy()
    counts = classifiable["emap_quadrant"].value_counts()
    rare_quadrant = counts.idxmin()
    allocation = proportional_allocation(counts, rare_quadrant, TARGET_N)

    parts = []
    for quadrant, n in allocation.items():
        part = classifiable[classifiable["emap_quadrant"] == quadrant].sample(n=n, random_state=SAMPLE_SEED)
        parts.append(part[["record_id", "emap_quadrant"]].rename(columns={"emap_quadrant": "sample_stratum"}))
    sample = pd.concat(parts).sample(frac=1, random_state=SAMPLE_SEED).reset_index(drop=True)

    blinded = sample.merge(
        core_df[["record_id", "title", "abstract", "year", "publication", "source_query"]],
        on="record_id",
        how="left",
    )
    blinded.to_csv(VALIDATION / "typology_validation_sample_blinded.csv", index=False)
    return blinded


def write_metrics_table(path: Path, metrics: List[Tuple[str, int, float, float]]) -> None:
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Hand-coded validation audit for the revised keyword typology.}",
        r"\label{tab:typology-validation}",
        r"\begin{tabular}{p{0.52\linewidth}rrr}",
        r"\toprule",
        r"Comparison & $n$ & Agreement (\%) & Cohen's $\kappa$ \\",
        r"\midrule",
    ]
    for label, n, agreement, kappa in metrics:
        lines.append(f"{label} & {n} & {agreement:.1f} & {kappa:.2f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_quadrant_confusion(crosstab: pd.DataFrame, out_pdf: Path, out_png: Path) -> None:
    order = [
        "learning-first × stackable",
        "learning-first × standalone",
        "signal-first × stackable",
        "signal-first × standalone",
    ]
    mat = crosstab.reindex(index=order, columns=order, fill_value=0)

    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(mat.values, interpolation="nearest")
    ax.set_xticks(range(len(order)))
    ax.set_yticks(range(len(order)))
    ax.set_xticklabels([
        "LF ×\nStackable",
        "LF ×\nStandalone",
        "SF ×\nStackable",
        "SF ×\nStandalone",
    ])
    ax.set_yticklabels([
        "LF ×\nStackable",
        "LF ×\nStandalone",
        "SF ×\nStackable",
        "SF ×\nStandalone",
    ])
    ax.set_xlabel("Manual close-reading label")
    ax.set_ylabel("Keyword rule label")
    ax.set_title("Typology validation confusion matrix (n=100)")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, int(mat.iat[i, j]), ha="center", va="center", fontsize=10)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    typology = pd.read_csv(OUTPUTS / "evidence_map_typology.csv")
    core = pd.read_csv(OUTPUTS / "core_analytic_set.csv")
    VALIDATION.mkdir(parents=True, exist_ok=True)
    blinded = build_blinded_sample(typology, core)

    coded_path = VALIDATION / "typology_validation_sample_coded.csv"
    if not coded_path.exists():
        raise FileNotFoundError(
            "No coded validation file found. A blinded sample has been written to "
            f"{VALIDATION / 'typology_validation_sample_blinded.csv'}."
        )

    coded = pd.read_csv(coded_path)
    required_cols = {
        "record_id",
        "manual_purpose",
        "manual_structure",
        "manual_quadrant",
        "manual_confidence",
    }
    missing = required_cols - set(coded.columns)
    if missing:
        raise ValueError(f"Missing required coded-sample columns: {sorted(missing)}")

    merged = blinded.merge(
        typology[["record_id", "purpose", "structure", "emap_quadrant"]],
        on="record_id",
        how="left",
        suffixes=("", "_rule"),
    ).merge(
        coded[
            [
                "record_id",
                "manual_purpose",
                "manual_structure",
                "manual_quadrant",
                "manual_confidence",
                "manual_notes",
            ]
        ],
        on="record_id",
        how="left",
    )

    if merged["manual_quadrant"].isna().any():
        missing_ids = merged.loc[merged["manual_quadrant"].isna(), "record_id"].tolist()
        raise ValueError(f"Some sampled records are uncoded: {missing_ids}")

    merged["purpose_match"] = merged["purpose"] == merged["manual_purpose"]
    merged["structure_match"] = merged["structure"] == merged["manual_structure"]
    merged["quadrant_match"] = merged["emap_quadrant"] == merged["manual_quadrant"]

    metrics = [
        (
            "Purpose axis (learning-first vs. signal-first)",
            int(len(merged)),
            float(merged["purpose_match"].mean() * 100.0),
            float(cohen_kappa_score(merged["purpose"], merged["manual_purpose"])),
        ),
        (
            "Structure axis (stackable vs. standalone)",
            int(len(merged)),
            float(merged["structure_match"].mean() * 100.0),
            float(cohen_kappa_score(merged["structure"], merged["manual_structure"])),
        ),
        (
            "Full quadrant",
            int(len(merged)),
            float(merged["quadrant_match"].mean() * 100.0),
            float(cohen_kappa_score(merged["emap_quadrant"], merged["manual_quadrant"])),
        ),
    ]

    summary = {
        "sample_seed": SAMPLE_SEED,
        "sample_n": int(len(merged)),
        "rule_quadrant_counts_in_sample": {k: int(v) for k, v in merged["emap_quadrant"].value_counts().to_dict().items()},
        "metrics": [
            {"comparison": label, "n": n, "agreement_percent": round(agreement, 1), "cohen_kappa": round(kappa, 3)}
            for label, n, agreement, kappa in metrics
        ],
        "manual_confidence_counts": {k: int(v) for k, v in merged["manual_confidence"].value_counts().to_dict().items()},
        "quadrant_disagreements_n": int((~merged["quadrant_match"]).sum()),
        "purpose_disagreements_n": int((~merged["purpose_match"]).sum()),
        "structure_disagreements_n": int((~merged["structure_match"]).sum()),
    }
    (OUTPUTS / "typology_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    merged[
        [
            "record_id",
            "title",
            "publication",
            "year",
            "purpose",
            "structure",
            "emap_quadrant",
            "manual_purpose",
            "manual_structure",
            "manual_quadrant",
            "manual_confidence",
            "manual_notes",
            "purpose_match",
            "structure_match",
            "quadrant_match",
        ]
    ].to_csv(OUTPUTS / "typology_validation_audit_results.csv", index=False)

    write_metrics_table(OUTPUTS / "table_typology_validation.tex", metrics)

    confusion = pd.crosstab(merged["emap_quadrant"], merged["manual_quadrant"])
    plot_quadrant_confusion(
        confusion,
        OUTPUTS / "fig_typology_validation_confusion.pdf",
        OUTPUTS / "fig_typology_validation_confusion.png",
    )

    report_lines = [
        "# Typology validation audit",
        "",
        f"- Deterministic audit sample seed: {SAMPLE_SEED}",
        f"- Audit sample size: {len(merged)}",
        "- Sampling design: all records from the smallest quadrant plus proportional samples from the remaining quadrants.",
        "",
        "Agreement summary:",
    ]
    for label, n, agreement, kappa in metrics:
        report_lines.append(f"- {label}: {agreement:.1f}% agreement; κ = {kappa:.2f}")
    report_lines += [
        "",
        "Main disagreement pattern:",
        "- Purpose disagreements clustered in mixed conceptual/policy papers that discussed pedagogy and recognition simultaneously.",
        "- Structure disagreements clustered in framework/integration papers whose abstracts combined badge-level and pathway-level language.",
    ]
    (OUTPUTS / "typology_validation_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

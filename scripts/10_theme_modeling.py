"""10_theme_modeling.py

Generate a *themes-first* landscape summary for the **core analytic set**.

This script is intended for a manuscript focusing on *themes in online graduate
micro-credentialing*. It takes the core analytic set (created by
`scripts/04d_make_core_analytic_set.py`) and produces:

- A data-driven set of **candidate themes** (topic model or clustering)
- A per-record assignment (for rapid coding / qualitative refinement)
- A short markdown report and a simple figure (theme sizes)

Design principles
-----------------
- Deterministic (seeded)
- Lightweight (scikit-learn only)
- Reviewer-auditable (transparent parameters + exports)

Inputs
------
- outputs/core_analytic_set.csv (required)

Outputs
-------
- outputs/theme_topics.csv
- outputs/theme_assignments.csv
- outputs/theme_coding_sheet.csv
- outputs/theme_model_report.md
- outputs/fig_theme_sizes.pdf

Usage
-----
NMF topic model (recommended starting point):

  python scripts/10_theme_modeling.py --method nmf --n-themes 12

KMeans clustering:

  python scripts/10_theme_modeling.py --method kmeans --n-themes 12

"""

# Reviewed/added for micro-credential study: 2026-01-22

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import OUTPUTS_DIR, ensure_dirs, write_csv


def _combine_text(row: pd.Series, fields: List[str]) -> str:
    parts: List[str] = []
    for f in fields:
        if f in row.index:
            v = str(row.get(f, "") or "").strip()
            if v and v.lower() != "nan":
                parts.append(v)
    return "\n".join(parts)


def _top_terms_from_components(components: np.ndarray, vocab: List[str], n: int) -> List[List[str]]:
    out: List[List[str]] = []
    for i in range(components.shape[0]):
        weights = components[i]
        idx = np.argsort(weights)[::-1][:n]
        out.append([vocab[j] for j in idx if 0 <= j < len(vocab)])
    return out


def _safe_str(x) -> str:
    return "" if x is None else str(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--core",
        type=str,
        default=str(OUTPUTS_DIR / "core_analytic_set.csv"),
        help="Path to outputs/core_analytic_set.csv",
    )
    parser.add_argument(
        "--method",
        choices=["nmf", "kmeans"],
        default="nmf",
        help="Theme extraction method (default: nmf)",
    )
    parser.add_argument(
        "--n-themes",
        type=int,
        default=12,
        help="Number of themes/components/clusters (default: 12)",
    )
    parser.add_argument(
        "--text-fields",
        type=str,
        default="title,abstract,keywords",
        help="Comma-separated fields to model (default: title,abstract,keywords)",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=6000,
        help="TF-IDF max features (default: 6000)",
    )
    parser.add_argument(
        "--min-df",
        type=int,
        default=2,
        help="TF-IDF min document frequency (default: 2)",
    )
    parser.add_argument(
        "--ngram-max",
        type=int,
        default=2,
        help="Max ngram length (default: 2)",
    )
    parser.add_argument(
        "--top-terms",
        type=int,
        default=12,
        help="Top terms to display per theme (default: 12)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    args = parser.parse_args()

    ensure_dirs()

    core_path = Path(args.core)
    if not core_path.exists():
        raise SystemExit(f"Missing {core_path}. Run scripts/04d_make_core_analytic_set.py first.")

    df = pd.read_csv(core_path, dtype=str).fillna("")
    if df.empty:
        raise SystemExit("Core analytic set is empty.")

    fields = [f.strip() for f in args.text_fields.split(",") if f.strip()]
    texts = [_combine_text(df.loc[i], fields) for i in range(df.shape[0])]

    # Vectorize
    vec = TfidfVectorizer(
        stop_words="english",
        max_features=int(args.max_features),
        min_df=int(args.min_df),
        ngram_range=(1, int(args.ngram_max)),
    )
    X = vec.fit_transform(texts)
    vocab = vec.get_feature_names_out().tolist()

    n_themes = int(max(2, args.n_themes))

    if args.method == "nmf":
        model = NMF(
            n_components=n_themes,
            random_state=int(args.seed),
            init="nndsvd",
            max_iter=400,
            alpha_W=0.0,
            alpha_H=0.0,
            l1_ratio=0.0,
        )
        W = model.fit_transform(X)
        H = model.components_

        top_terms = _top_terms_from_components(H, vocab, int(args.top_terms))

        # Assign each doc to its strongest topic
        theme_id = W.argmax(axis=1).astype(int)
        theme_score = W.max(axis=1)

    else:
        model = KMeans(
            n_clusters=n_themes,
            random_state=int(args.seed),
            n_init=10,
        )
        theme_id = model.fit_predict(X).astype(int)

        # For kmeans, approximate a confidence score as cosine similarity to centroid
        # (X and centroids are in TF-IDF space)
        centroids = model.cluster_centers_
        # Normalize centroids
        cen_norm = np.linalg.norm(centroids, axis=1, keepdims=True)
        cen_norm[cen_norm == 0] = 1.0
        centroids_n = centroids / cen_norm

        # Normalize X rows (sparse)
        # Use squared norm to avoid densifying too much
        x_norm = np.sqrt(X.multiply(X).sum(axis=1)).A1
        x_norm[x_norm == 0] = 1.0

        # similarity = (X · centroid) / (||X|| ||centroid||)
        # We compute only for assigned centroid for efficiency
        theme_score = np.zeros(X.shape[0], dtype=float)
        for k in range(n_themes):
            idx = np.where(theme_id == k)[0]
            if idx.size == 0:
                continue
            # X[idx] is sparse; dot with centroid vector
            sim = X[idx].dot(centroids_n[k]).A1
            theme_score[idx] = sim / x_norm[idx]

        top_terms = _top_terms_from_components(centroids, vocab, int(args.top_terms))

    # Theme summary table
    counts = pd.Series(theme_id).value_counts().sort_index()
    topic_rows: List[dict] = []
    for k in range(n_themes):
        n_k = int(counts.get(k, 0))
        terms = "; ".join(top_terms[k]) if k < len(top_terms) else ""
        topic_rows.append(
            {
                "theme_id": k,
                "n_records": n_k,
                "top_terms": terms,
            }
        )

    topics_df = pd.DataFrame(topic_rows).sort_values(by=["n_records", "theme_id"], ascending=[False, True])
    write_csv(OUTPUTS_DIR / "theme_topics.csv", topics_df)

    # Per-record assignment table (analysis-ready)
    df_out = df.copy()
    df_out["theme_id"] = theme_id
    df_out["theme_score"] = [f"{float(s):.4f}" for s in theme_score]
    df_out["theme_top_terms"] = [
        "; ".join(top_terms[int(t)]) if int(t) < len(top_terms) else "" for t in theme_id
    ]

    keep_cols = [
        c
        for c in [
            "record_id",
            "theme_id",
            "theme_score",
            "theme_top_terms",
            "source_query",
            "year",
            "publication",
            "title",
            "doi",
            "url",
        ]
        if c in df_out.columns
    ]
    assignments = df_out[keep_cols].copy()
    write_csv(OUTPUTS_DIR / "theme_assignments.csv", assignments)

    # Coding sheet (includes abstract for rapid qualitative refinement)
    coding_cols = [
        c
        for c in [
            "record_id",
            "theme_id",
            "theme_top_terms",
            "title",
            "abstract",
            "keywords",
            "url",
            "human_theme_label",
            "human_theme_notes",
            "coder",
        ]
        if c in df_out.columns
    ]
    coding = df_out.copy()
    # Ensure manual columns exist
    for c in ["human_theme_label", "human_theme_notes", "coder"]:
        if c not in coding.columns:
            coding[c] = ""
    coding_sheet = coding[coding_cols]
    write_csv(OUTPUTS_DIR / "theme_coding_sheet.csv", coding_sheet)

    # Figure: theme sizes
    sizes = topics_df.sort_values(by="theme_id").set_index("theme_id")["n_records"]
    plt.figure(figsize=(6.5, 3.2))
    plt.bar(sizes.index.astype(str), sizes.values)
    plt.title("Candidate theme sizes (core analytic set)")
    plt.xlabel("Theme ID")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "fig_theme_sizes.pdf")
    plt.close()

    # Markdown report
    lines: List[str] = []
    lines.append("# Theme modeling report\n\n")
    lines.append(f"Input: `{core_path}` ({len(df)} records)\n\n")
    lines.append(f"Method: **{args.method}**\n\n")
    lines.append("## Parameters\n\n")
    # Note: keep this short but auditable
    lines.append(f"- n_themes: {n_themes}\n")
    lines.append(f"- text_fields: {', '.join(fields)}\n")
    lines.append(f"- tfidf: max_features={int(args.max_features)}, min_df={int(args.min_df)}, ngram_max={int(args.ngram_max)}\n")
    lines.append(f"- seed: {int(args.seed)}\n\n")

    lines.append("## Candidate themes (auto-generated)\n\n")
    # Show top terms for each theme, ordered by size
    for _, r in topics_df.iterrows():
        lines.append(f"### Theme {int(r['theme_id'])} (n={int(r['n_records'])})\n\n")
        lines.append(f"Top terms: {r['top_terms']}\n\n")

    lines.append("## Outputs\n\n")
    lines.append("- `outputs/theme_topics.csv`\n")
    lines.append("- `outputs/theme_assignments.csv`\n")
    lines.append("- `outputs/theme_coding_sheet.csv`\n")
    lines.append("- `outputs/fig_theme_sizes.pdf`\n")

    (OUTPUTS_DIR / "theme_model_report.md").write_text("".join(lines), encoding="utf-8")

    print("Wrote outputs/theme_topics.csv")
    print("Wrote outputs/theme_assignments.csv")
    print("Wrote outputs/theme_coding_sheet.csv")
    print("Wrote outputs/theme_model_report.md")
    print("Wrote outputs/fig_theme_sizes.pdf")


if __name__ == "__main__":
    main()

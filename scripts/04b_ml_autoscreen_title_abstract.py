"""04b_ml_autoscreen_title_abstract.py

ML-assisted (or seedless) title/abstract screening.

Two modes
---------
1) **Human-seeded ML** (default):
   - You label a small seed set in `ta_decision` (include/exclude/maybe).
   - This script trains a transparent text classifier and auto-fills only
     high-confidence decisions.

2) **Seedless weak-supervision + ensemble ML** (optional):
   - If you have *no* manual labels, this script can generate a pseudo-training
     set using transparent keyword/phrase rules ("weak supervision"), then
     train an ensemble of simple classifiers.

The seedless approach is designed to be:
- **auditable** (rule sets and training-set selection are logged), and
- **conservative** (it prefers 'maybe'/uncertain rather than hard exclusion).

Important note
--------------
Fully automated screening is *not* a replacement for expert judgment. For a
high-stakes systematic review claim, most reviewers expect at least some human
verification. That said, for evidence mapping or rapid
mapping, an auditable, seedless pipeline can still be useful—especially when
paired with optional audit sampling.

Outputs
-------
Updates `outputs/title_abstract_screening.csv` and writes:
- `outputs/title_abstract_predictions.csv`
- `outputs/title_abstract_uncertain.csv`
- `outputs/ml_title_abstract_report.json` (+ .md)
- `outputs/ml_title_abstract_methods_snippet.tex` (optional)
- `outputs/notes/auto_screening_logic.md` (seedless mode)

"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import argparse
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ml_screening import (
    LogRegConfig,
    TfidfConfig,
    TfidfVectorizer,
    as_jsonable,
    cross_validate,
    predict_proba,
    train_logreg_sgd,
)
from utils import OUTPUTS_DIR, ensure_dirs, load_config, now_iso, write_csv, write_json
from weak_supervision import (
    WeakSupervisionConfig,
    apply_weak_labels,
    config_from_yaml,
    pick_training_indices,
    summarize_weak_labels,
)


def _combine_text(row: pd.Series, fields: List[str]) -> str:
    parts: List[str] = []
    for f in fields:
        if f in row.index:
            val = str(row[f] or "").strip()
            if val and val.lower() != "nan":
                parts.append(val)
    return "\n".join(parts)


def _get_cfg_defaults() -> Dict[str, Any]:
    cfg = load_config()
    ml_cfg = cfg.get("ml_screening", {}) if isinstance(cfg, dict) else {}
    ws_cfg = cfg.get("weak_supervision", {}) if isinstance(cfg, dict) else {}
    return {
        "text_fields": ml_cfg.get("text_fields", ["title", "abstract", "keywords"]),
        "max_features": int(ml_cfg.get("max_features", 20000)),
        "min_df": int(ml_cfg.get("min_df", 2)),
        "ngram_max": int(ml_cfg.get("ngram_max", 2)),
        "n_epochs": int(ml_cfg.get("n_epochs", 25)),
        "lr": float(ml_cfg.get("learning_rate", ml_cfg.get("lr", 0.5))),
        "l2": float(ml_cfg.get("l2", 0.0005)),
        "seed": int(ml_cfg.get("random_seed", 42)),
        "include_threshold": float(ml_cfg.get("include_threshold", 0.85)),
        "exclude_threshold": float(ml_cfg.get("exclude_threshold", 0.05)),
        # Seedless / weak-supervision defaults
        "seedless_enabled": bool(ws_cfg.get("enabled", True)),
        "weak_min_per_class": int(ws_cfg.get("weak_min_per_class", 80)),
        "weak_max_per_class": int(ws_cfg.get("weak_max_per_class", 250)),
        "ensemble_models": int(ws_cfg.get("ensemble_models", 5)),
        "ensemble_max_std": float(ws_cfg.get("ensemble_max_std", 0.12)),
        "resolve_uncertain": str(ws_cfg.get("resolve_uncertain", "maybe")),
    }


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    # Screening decision columns
    for col in ["ta_decision", "ta_reason", "ta_notes", "ta_coder", "ta_timestamp"]:
        if col not in df.columns:
            df[col] = ""

    # Model provenance columns
    if "ta_model_score" not in df.columns:
        df["ta_model_score"] = ""
    if "ta_model_score_std" not in df.columns:
        df["ta_model_score_std"] = ""
    if "ta_decision_source" not in df.columns:
        df["ta_decision_source"] = ""

    return df


def _build_training_from_manual(
    df: pd.DataFrame,
    texts_all: List[str],
) -> Tuple[List[str], List[int], List[int]]:
    labeled_mask = df["ta_decision"].str.lower().isin(["include", "exclude", "maybe"])
    labeled_df = df.loc[labeled_mask].copy()
    labeled_indices = labeled_df.index.tolist()
    texts_labeled = [texts_all[i] for i in labeled_indices]

    # Map labels: include/maybe -> 1, exclude -> 0
    y_labeled: List[int] = []
    for v in labeled_df["ta_decision"].str.lower().tolist():
        y_labeled.append(0 if v == "exclude" else 1)

    return texts_labeled, y_labeled, labeled_indices


def _write_seedless_logic_notes(
    ws_cfg: WeakSupervisionConfig,
    ws_counts: Dict[str, int],
    train_counts: Dict[str, int],
    include_th: float,
    exclude_th: float,
    n_models: int,
    max_std: float,
) -> Path:
    notes_dir = OUTPUTS_DIR / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    out = notes_dir / "auto_screening_logic.md"

    lines: List[str] = []
    lines.append("# Seedless ML screening logic (weak supervision + ensemble)\n\n")
    lines.append("This file is auto-generated to support auditability.\n\n")

    lines.append("## Weak supervision rule sets\n\n")
    lines.append("### Core context gates\n")
    lines.append(f"- Higher-education context terms: {len(ws_cfg.he_context_terms)}\n")
    lines.append(f"- Micro-credential context terms: {len(ws_cfg.ai_terms)}\n\n")

    lines.append("### Topic groups (each adds +1 to the score if matched)\n")
    for g, terms in ws_cfg.topic_groups.items():
        lines.append(f"- {g}: {len(terms)} terms\n")
    lines.append("\n")

    lines.append("### Exclusion/penalty signals\n")
    lines.append(f"- K12 terms (penalize when HE context missing): {len(ws_cfg.k12_terms)}\n")
    lines.append(f"- Technical-only signals (penalize when HE context missing): {len(ws_cfg.technical_only_terms)}\n")
    lines.append(f"- Medical/clinical signals (penalize when HE context missing): {len(ws_cfg.medical_clinical_terms)}\n\n")

    lines.append("### Score-to-label thresholds\n")
    lines.append(f"- Include if score >= {ws_cfg.include_score_threshold} AND HE+micro-credential context present\n")
    lines.append(f"- Exclude if score <= {ws_cfg.exclude_score_threshold} OR missing HE/micro-credential context\n\n")

    lines.append("## Weak-label yield\n\n")
    lines.append(f"- weak include: {ws_counts.get('include', 0)}\n")
    lines.append(f"- weak exclude: {ws_counts.get('exclude', 0)}\n")
    lines.append(f"- weak unknown: {ws_counts.get('unknown', 0)}\n\n")

    lines.append("## Pseudo-training set\n\n")
    lines.append(
        "A pseudo-training set is created by selecting high-confidence weak labels, "
        "stratified by source_query when available to preserve topical breadth.\n\n"
    )
    lines.append(f"- positives used for training: {train_counts.get('pos', 0)}\n")
    lines.append(f"- negatives used for training: {train_counts.get('neg', 0)}\n\n")

    lines.append("## Ensemble scoring + decision policy\n\n")
    lines.append(f"- ensemble models: {n_models}\n")
    lines.append(f"- include if mean P(include) >= {include_th:.2f} and std <= {max_std:.2f}\n")
    lines.append(f"- exclude if mean P(include) <= {exclude_th:.2f} and std <= {max_std:.2f}\n\n")

    lines.append("## How to modify\n\n")
    lines.append(
        "Edit `config.yaml` under `weak_supervision:` to adjust term lists, "
        "score thresholds, and ensemble settings. Re-run this script to regenerate.\n"
    )

    out.write_text("".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--file",
        type=str,
        default=str(OUTPUTS_DIR / "title_abstract_screening.csv"),
        help="Path to title/abstract screening CSV (default: outputs/title_abstract_screening.csv)",
    )
    parser.add_argument(
        "--min-labeled",
        type=int,
        default=60,
        help="Minimum number of human-labeled records required to train in manual mode (default: 60)",
    )
    parser.add_argument(
        "--include-threshold",
        type=float,
        default=None,
        help="Auto-include if mean P(include) >= this threshold (overrides config.yaml)",
    )
    parser.add_argument(
        "--exclude-threshold",
        type=float,
        default=None,
        help="Auto-exclude if mean P(include) <= this threshold (overrides config.yaml)",
    )
    parser.add_argument(
        "--seedless",
        action="store_true",
        help="Force seedless mode (weak supervision) even if there are some human labels",
    )
    parser.add_argument(
        "--resolve-uncertain",
        choices=["blank", "maybe", "include", "exclude"],
        default=None,
        help="In seedless mode, how to fill records that remain uncertain (default: config.yaml weak_supervision.resolve_uncertain, usually 'maybe').",
    )
    parser.add_argument(
        "--write-latex-snippet",
        action="store_true",
        help="Write outputs/ml_title_abstract_methods_snippet.tex",
    )
    # Backwards-compatible alias
    parser.add_argument(
        "--write-methods-snippet",
        action="store_true",
        help="Alias for --write-latex-snippet",
    )
    args = parser.parse_args()

    ensure_dirs()

    cfg = load_config()
    defaults = _get_cfg_defaults()

    include_th = defaults["include_threshold"] if args.include_threshold is None else float(args.include_threshold)
    exclude_th = defaults["exclude_threshold"] if args.exclude_threshold is None else float(args.exclude_threshold)

    if not (0.0 <= exclude_th <= 1.0 and 0.0 <= include_th <= 1.0):
        raise SystemExit("Thresholds must be between 0 and 1")
    if exclude_th >= include_th:
        raise SystemExit("exclude-threshold must be < include-threshold")

    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run scripts/03_prepare_title_abstract_screening.py first.")

    # Backup
    backup = path.with_suffix(path.suffix + f".bak_{now_iso().replace(':','').replace('+','')}")
    shutil.copy2(path, backup)

    df = pd.read_csv(path, dtype=str).fillna("")
    df = _ensure_columns(df)

    # Build texts
    fields = list(defaults["text_fields"])
    texts_all = [_combine_text(df.loc[i], fields) for i in range(df.shape[0])]

    # Manual labels?
    texts_labeled, y_labeled, labeled_indices = _build_training_from_manual(df, texts_all)

    use_seedless = args.seedless or (len(texts_labeled) < args.min_labeled)
    if use_seedless and not defaults["seedless_enabled"]:
        raise SystemExit(
            "Seedless mode requested/needed but weak_supervision.enabled is false in config.yaml. "
            "Either enable it or add some manual labels."
        )

    training_source = "manual"
    seedless_meta: Dict[str, Any] = {}

    if use_seedless:
        # -----------------------------
        # Seedless weak supervision path
        # -----------------------------
        ws_cfg = config_from_yaml(cfg)
        df_ws = apply_weak_labels(df, texts_all, ws_cfg)
        ws_counts = summarize_weak_labels(df_ws)

        pos_idx, neg_idx = pick_training_indices(
            df_ws,
            max_per_class=defaults["weak_max_per_class"],
            min_per_class=defaults["weak_min_per_class"],
            stratify_by="source_query",
        )

        if len(pos_idx) < defaults["weak_min_per_class"] or len(neg_idx) < defaults["weak_min_per_class"]:
            raise SystemExit(
                "Seedless mode could not construct a large enough pseudo-training set from weak labels.\n"
                f"Got pos={len(pos_idx)} neg={len(neg_idx)} (need >= {defaults['weak_min_per_class']} each).\n"
                "Fix by (a) broadening your OpenAlex queries, (b) lowering weak_supervision.include_score_threshold, "
                "or (c) doing a small human seed label."
            )

        labeled_indices = pos_idx + neg_idx
        texts_labeled = [texts_all[i] for i in labeled_indices]
        y_labeled = [1] * len(pos_idx) + [0] * len(neg_idx)

        # Persist weak-supervision columns back into the screening file for auditability
        df = df_ws

        training_source = "weak_supervision"
        seedless_meta = {
            "weak_label_counts": ws_counts,
            "pseudo_training": {
                "pos_n": len(pos_idx),
                "neg_n": len(neg_idx),
                "max_per_class": defaults["weak_max_per_class"],
                "min_per_class": defaults["weak_min_per_class"],
                "stratify_by": "source_query",
            },
            "weak_supervision_config": as_jsonable(ws_cfg),
        }

        # Write notes file
        _write_seedless_logic_notes(
            ws_cfg=ws_cfg,
            ws_counts=ws_counts,
            train_counts={"pos": len(pos_idx), "neg": len(neg_idx)},
            include_th=include_th,
            exclude_th=exclude_th,
            n_models=int(defaults["ensemble_models"]),
            max_std=float(defaults["ensemble_max_std"]),
        )

    # -----------------------------
    # Train + score
    # -----------------------------

    tfidf_cfg = TfidfConfig(
        max_features=int(defaults["max_features"]),
        min_df=int(defaults["min_df"]),
        ngram_max=int(defaults["ngram_max"]),
    )
    logreg_cfg = LogRegConfig(
        n_epochs=int(defaults["n_epochs"]),
        lr=float(defaults["lr"]),
        l2=float(defaults["l2"]),
        seed=int(defaults["seed"]),
    )

    cv = cross_validate(
        texts=texts_labeled,
        labels=y_labeled,
        tfidf_cfg=tfidf_cfg,
        logreg_cfg=logreg_cfg,
        k=5,
        threshold=0.5,
    )

    # Vectorize using a single vocab for ensemble stability
    vec = TfidfVectorizer(tfidf_cfg).fit(texts_labeled)
    X_labeled = vec.transform(texts_labeled)
    X_all = vec.transform(texts_all)

    n_models = int(max(1, defaults["ensemble_models"]))
    max_std = float(defaults["ensemble_max_std"])

    # Build bootstrap ensemble
    rng = np.random.default_rng(int(defaults["seed"]))
    pos_rel = [i for i, y in enumerate(y_labeled) if y == 1]
    neg_rel = [i for i, y in enumerate(y_labeled) if y == 0]

    probs_ens = np.zeros((n_models, len(texts_all)), dtype=float)

    for m in range(n_models):
        # Balanced bootstrap sample
        samp_pos = rng.choice(pos_rel, size=len(pos_rel), replace=True)
        samp_neg = rng.choice(neg_rel, size=len(neg_rel), replace=True)
        samp = np.concatenate([samp_pos, samp_neg])

        X_samp = [X_labeled[i] for i in samp.tolist()]
        y_samp = [y_labeled[i] for i in samp.tolist()]

        # Different seed per model for slight stochasticity
        cfg_m = LogRegConfig(n_epochs=logreg_cfg.n_epochs, lr=logreg_cfg.lr, l2=logreg_cfg.l2, seed=logreg_cfg.seed + 31 * m)
        w, b = train_logreg_sgd(X_samp, y_samp, n_features=len(vec.vocab_), cfg=cfg_m)
        probs_ens[m, :] = np.array(predict_proba(X_all, w, b), dtype=float)

    probs_mean = probs_ens.mean(axis=0)
    probs_std = probs_ens.std(axis=0)

    # -----------------------------
    # Fill decisions
    # -----------------------------

    resolve_uncertain = defaults["resolve_uncertain"] if args.resolve_uncertain is None else str(args.resolve_uncertain)

    n_auto_inc = 0
    n_auto_exc = 0
    n_uncertain = 0

    for i in range(df.shape[0]):
        p = float(probs_mean[i])
        s = float(probs_std[i])

        df.at[i, "ta_model_score"] = f"{p:.4f}"
        df.at[i, "ta_model_score_std"] = f"{s:.4f}"

        # Preserve manual decisions
        if str(df.at[i, "ta_decision"]).strip():
            if not str(df.at[i, "ta_decision_source"]).strip():
                df.at[i, "ta_decision_source"] = "manual"
            continue

        # Auto decisions require both threshold + ensemble agreement
        if p >= include_th and s <= max_std:
            df.at[i, "ta_decision"] = "include"
            df.at[i, "ta_decision_source"] = "ml_ensemble_auto_include"
            n_auto_inc += 1
        elif p <= exclude_th and s <= max_std:
            df.at[i, "ta_decision"] = "exclude"
            df.at[i, "ta_decision_source"] = "ml_ensemble_auto_exclude"
            n_auto_exc += 1
        else:
            df.at[i, "ta_decision_source"] = "ml_ensemble_uncertain"
            n_uncertain += 1
            if use_seedless:
                # In seedless mode, you asked for no manual actions.
                # We therefore resolve uncertain cases according to the chosen policy.
                if resolve_uncertain in {"include", "exclude", "maybe"}:
                    df.at[i, "ta_decision"] = resolve_uncertain

    write_csv(path, df)

    # Convenience exports
    pred_cols = [
        c
        for c in [
            "record_id",
            "title",
            "year",
            "publication",
            "source_query",
            "ta_model_score",
            "ta_model_score_std",
            "ta_decision",
            "ta_decision_source",
            "ws_label",
            "ws_score",
            "ws_groups",
        ]
        if c in df.columns
    ]
    pred = df[pred_cols].copy()
    pred_out = OUTPUTS_DIR / "title_abstract_predictions.csv"
    write_csv(pred_out, pred)

    uncertain = df.loc[df["ta_decision_source"] == "ml_ensemble_uncertain"].copy()
    # Sort by uncertainty: close to 0.5 or high ensemble disagreement
    try:
        uncertain["ml_uncertainty"] = (0.5 - uncertain["ta_model_score"].astype(float)).abs() + uncertain["ta_model_score_std"].astype(float)
        uncertain = uncertain.sort_values(by="ml_uncertainty", ascending=True)
    except Exception:
        pass

    uncertain_out = OUTPUTS_DIR / "title_abstract_uncertain.csv"
    write_csv(uncertain_out, uncertain)

    report: Dict[str, Any] = {
        "ran_at_utc": now_iso(),
        "screening_file": str(path),
        "mode": "seedless" if use_seedless else "manual_seeded",
        "training_source": training_source,
        "thresholds": {
            "include_threshold": include_th,
            "exclude_threshold": exclude_th,
            "ensemble_max_std": max_std,
            "resolve_uncertain": resolve_uncertain if use_seedless else "blank",
        },
        "training": {
            "n_labeled": int(len(texts_labeled)),
            "n_positive": int(sum(y_labeled)),
            "n_negative": int(len(y_labeled) - sum(y_labeled)),
            "tfidf": asdict(tfidf_cfg),
            "logreg": asdict(logreg_cfg),
            "cv_metrics": cv,
            "ensemble_models": n_models,
        },
        "autoscreening": {
            "n_total": int(df.shape[0]),
            "n_auto_included": int(n_auto_inc),
            "n_auto_excluded": int(n_auto_exc),
            "n_uncertain": int(n_uncertain),
        },
        "seedless_meta": seedless_meta,
        "notes": (
            "Seedless weak-supervision screening is intended for rapid mapping and evidence mapping. "
            "For reviewer-sensitive systematic review claims, add at least a small human audit of auto-exclusions." 
        ),
    }

    out_json = OUTPUTS_DIR / "ml_title_abstract_report.json"
    write_json(out_json, report)

    # Human-readable markdown report
    md_lines: List[str] = []
    md_lines.append("# ML screening report (title/abstract)\n\n")
    md_lines.append(f"Ran at (UTC): {report['ran_at_utc']}\n\n")
    md_lines.append(f"Mode: {report['mode']}\n\n")

    md_lines.append("## Training\n\n")
    md_lines.append(f"Training source: {training_source}\n")
    md_lines.append(f"Labeled records used: {report['training']['n_labeled']}\n")
    md_lines.append(f"Positives: {report['training']['n_positive']}\n")
    md_lines.append(f"Negatives: {report['training']['n_negative']}\n\n")

    md_lines.append("Cross-val (on training labels)\n")
    md_lines.append(f"- precision(mean): {cv.get('precision_mean')}\n")
    md_lines.append(f"- recall(mean): {cv.get('recall_mean')}\n")
    md_lines.append(f"- f1(mean): {cv.get('f1_mean')}\n\n")

    md_lines.append("## Auto decisions\n\n")
    md_lines.append(f"Include threshold: {include_th}\n")
    md_lines.append(f"Exclude threshold: {exclude_th}\n")
    md_lines.append(f"Ensemble max std: {max_std}\n")
    if use_seedless:
        md_lines.append(f"Resolve uncertain as: {resolve_uncertain}\n")
    md_lines.append("\n")

    md_lines.append(f"Auto-included: {n_auto_inc}\n")
    md_lines.append(f"Auto-excluded: {n_auto_exc}\n")
    md_lines.append(f"Uncertain flagged: {n_uncertain}\n\n")

    if use_seedless:
        notes_path = OUTPUTS_DIR / "notes" / "auto_screening_logic.md"
        if notes_path.exists():
            md_lines.append(f"See logic notes: {notes_path}\n")

    (OUTPUTS_DIR / "ml_title_abstract_report.md").write_text("".join(md_lines), encoding="utf-8")

    # Optional LaTeX snippet
    if args.write_latex_snippet or args.write_methods_snippet:
        if use_seedless:
            tex = rf"""% Auto-generated by scripts/04b_ml_autoscreen_title_abstract.py
% Seedless mode (weak supervision + ensemble).
% Paste into an appendix/methods section and edit wording to match your venue.

We used an auditable, seedless screening procedure to triage title/abstract records for an evidence map. First, we applied transparent keyword/phrase heuristics (weak supervision) to assign provisional include/exclude labels when both (i) higher-education context terms and (ii) micro-credential context terms were present, with additional topic-group matches contributing to a score. High-confidence weak labels were used to construct a pseudo-training set (n={report['training']['n_labeled']}; positives={report['training']['n_positive']}; negatives={report['training']['n_negative']}). We then trained an ensemble of {n_models} lightweight text classifiers (TF--IDF features; logistic regression trained via stochastic gradient descent) and scored all records. Records were labeled include if the ensemble mean inclusion probability exceeded {include_th:.2f} and the ensemble standard deviation was below {max_std:.2f}; records were labeled exclude if the mean probability was below {exclude_th:.2f} with the same agreement constraint. Remaining uncertain cases were conservatively resolved as \texttt{{{resolve_uncertain}}} to avoid false negatives. The full audit trail (rule sets, weak-label scores, model probabilities, and decision provenance) was retained in the screening spreadsheet and JSON reports.
"""
        else:
            tex = rf"""% Auto-generated by scripts/04b_ml_autoscreen_title_abstract.py
% Manual-seeded mode.

We used a semi-automated title/abstract screening approach to reduce manual burden while maintaining an auditable protocol. A seed set of {report['training']['n_labeled']} records was manually labeled (include/exclude; treating \texttt{{maybe}} as provisional include). We trained a lightweight text classifier (TF--IDF features; logistic regression via stochastic gradient descent) on the labeled set and applied it to the remaining records. We auto-included records with $P(\mathrm{{include}}) \ge {include_th:.2f}$ and auto-excluded records with $P(\mathrm{{include}}) \le {exclude_th:.2f}$, leaving intermediate cases for human review. The classifier's mean cross-validated precision/recall/F1 on the labeled set was {cv.get('precision_mean'):.3f}/{cv.get('recall_mean'):.3f}/{cv.get('f1_mean'):.3f}. All predictions and decision provenance were retained in the screening spreadsheet for auditability.
"""

        (OUTPUTS_DIR / "ml_title_abstract_methods_snippet.tex").write_text(tex, encoding="utf-8")

    print(f"Updated {path} (backup: {backup.name})")
    print(f"Wrote {pred_out}")
    print(f"Wrote {uncertain_out}")
    print(f"Wrote {out_json}")
    if use_seedless:
        print("Seedless notes: outputs/notes/auto_screening_logic.md")


if __name__ == "__main__":
    main()

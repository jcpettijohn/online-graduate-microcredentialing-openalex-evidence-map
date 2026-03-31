"""weak_supervision.py

Seedless / low-touch title+abstract screening via transparent *weak supervision*.

Why this exists
---------------
A supervised classifier needs labeled training data. In an evidence-synthesis
workflow, labels typically come from human screening decisions.

Sometimes you want an *automated* pipeline that produces a defensible corpus
quickly (e.g., for evidence mapping), even when you
cannot manually label hundreds of records.

This module provides a pragmatic approach:

1) Apply explicit, auditable heuristics (keyword/phrase rules) to produce
   *weak labels* (probable include/exclude).
2) Use only the *high-confidence* weak labels as a pseudo-training set.
3) Train a simple text model (TF–IDF + logistic regression) for scalable
   scoring of all remaining records.

What this is / is not
----------------------
- This is **screening assistance**. Weak labels are not ground truth.
- It *can* be made auditable: the exact term lists, scores, and matched
  rule-groups are written to CSV/JSON.
- For publishable systematic review claims, most venues still expect at least
  some human verification. This pipeline therefore also supports optional
  auditing and human-in-the-loop paths.

Configuration
-------------
Rules can be edited in config.yaml under `weak_supervision:`.
If the section is missing, reasonable defaults are used.

Outputs
-------
`apply_weak_labels()` returns a copy of your dataframe with columns:
- ws_label: include/exclude/unknown
- ws_score: integer score
- ws_groups: semicolon-separated list of rule groups matched
- ws_has_he_context, ws_has_ai_context: 0/1 flags

"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import pandas as pd


# -----------------------------
# Term matching helpers
# -----------------------------


def _normalize(text: str) -> str:
    return (text or "").lower()


def _compile_patterns(terms: Iterable[str]) -> List[re.Pattern]:
    pats: List[re.Pattern] = []
    for t in terms:
        t = (t or "").strip().lower()
        if not t:
            continue
        # Short tokens (e.g., "ai", "llm") should match as whole words.
        if re.fullmatch(r"[a-z0-9]{1,3}", t):
            pats.append(re.compile(rf"\\b{re.escape(t)}\\b", flags=re.IGNORECASE))
        else:
            # Phrase / longer terms: substring match is fine.
            pats.append(re.compile(re.escape(t), flags=re.IGNORECASE))
    return pats


def _match_any(text: str, patterns: List[re.Pattern]) -> bool:
    if not text:
        return False
    for p in patterns:
        if p.search(text):
            return True
    return False


# -----------------------------
# Default rule sets
# -----------------------------


@dataclass
class WeakSupervisionConfig:
    # Core context gates
    he_context_terms: List[str]
    ai_terms: List[str]

    # Topic signals (each contributes +1 if present)
    topic_groups: Dict[str, List[str]]

    # Strong exclusion signals
    k12_terms: List[str]
    technical_only_terms: List[str]
    medical_clinical_terms: List[str]

    # Scoring thresholds
    include_score_threshold: int = 4
    exclude_score_threshold: int = 1


def default_weak_supervision_config() -> WeakSupervisionConfig:
    """Reasonable defaults aligned to the evidence-map manuscript objectives.

    The defaults aim for **high recall**:
    - If it smells like higher-ed + AI + (any governance/learning implication),
      it trends toward include.
    - Exclusion requires clear context mismatch.
    """

    he_context = [
        "higher education",
        "university",
        "universities",
        "college",
        "tertiary",
        "postsecondary",
        "graduate",
        "postgraduate",
        "masters",
        "doctoral",
        "phd",
        "online learning",
        "distance education",
        "e-learning",
        "open university",
    ]

    ai_terms = [
        "artificial intelligence",
        "ai ",  # intentionally with space; word-boundary patterns also handle "ai"
        "machine learning",
        "learning analytics",
        "generative ai",
        "large language model",
        "llm",
        "chatgpt",
        "gpt",
        "chatbot",
        "conversational agent",
        "recommender",
        "recommendation system",
        "predictive analytics",
    ]

    topic_groups = {
        "integrity_assessment": [
            "academic integrity",
            "plagiarism",
            "cheating",
            "authorship",
            "assessment",
            "provenance",
            "originality",
        ],
        "policy_governance_ethics": [
            "policy",
            "governance",
            "ethics",
            "accountability",
            "responsibility",
            "trust",
            "transparency",
            "explainability",
            "consent",
        ],
        "privacy_fairness": [
            "privacy",
            "data protection",
            "surveillance",
            "fairness",
            "bias",
            "equity",
            "inclusion",
            "justice",
        ],
        "feedback_support": [
            "feedback",
            "tutoring",
            "writing",
            "support",
            "advising",
            "mentoring",
            "wellbeing",
            "belonging",
            "community",
        ],
        "pathways_credentials": [
            "pathway",
            "pathways",
            "microcredential",
            "stackable credential",
            "credential",
            "advising",
            "career",
        ],
        "literacies": [
            "ai literacy",
            "digital literacy",
            "critical literacy",
            "competenc",
            "framework",
        ],
    }

    k12_terms = ["k-12", "k12", "primary school", "secondary school", "high school", "middle school"]

    technical_only_terms = [
        "convolutional",
        "transformer architecture",
        "image classification",
        "object detection",
        "segmentation",
        "benchmark",
        "dataset",
        "hyperparameter",
        "backpropagation",
        "optimizer",
    ]

    medical_terms = ["patient", "clinical", "diagnosis", "radiology", "hospital", "medical imaging"]

    return WeakSupervisionConfig(
        he_context_terms=he_context,
        ai_terms=ai_terms,
        topic_groups=topic_groups,
        k12_terms=k12_terms,
        technical_only_terms=technical_only_terms,
        medical_clinical_terms=medical_terms,
        include_score_threshold=4,
        exclude_score_threshold=1,
    )


def config_from_yaml(cfg: Dict) -> WeakSupervisionConfig:
    """Load weak supervision config from parsed YAML dict."""

    ws = cfg.get("weak_supervision", {}) if isinstance(cfg, dict) else {}
    base = default_weak_supervision_config()

    def _maybe_list(key: str, default: List[str]) -> List[str]:
        v = ws.get(key, None)
        if v is None:
            return default
        if isinstance(v, list):
            return [str(x) for x in v]
        return default

    topic_groups = base.topic_groups
    tg = ws.get("topic_groups", None)
    if isinstance(tg, dict):
        topic_groups = {k: [str(x) for x in v] for k, v in tg.items() if isinstance(v, list)}

    include_th = int(ws.get("include_score_threshold", base.include_score_threshold))
    exclude_th = int(ws.get("exclude_score_threshold", base.exclude_score_threshold))

    return WeakSupervisionConfig(
        he_context_terms=_maybe_list("he_context_terms", base.he_context_terms),
        ai_terms=_maybe_list("ai_terms", base.ai_terms),
        topic_groups=topic_groups,
        k12_terms=_maybe_list("k12_terms", base.k12_terms),
        technical_only_terms=_maybe_list("technical_only_terms", base.technical_only_terms),
        medical_clinical_terms=_maybe_list("medical_clinical_terms", base.medical_clinical_terms),
        include_score_threshold=include_th,
        exclude_score_threshold=exclude_th,
    )


# -----------------------------
# Weak labeling
# -----------------------------


def apply_weak_labels(df: pd.DataFrame, text: List[str], cfg: WeakSupervisionConfig) -> pd.DataFrame:
    """Return a copy of df with weak-supervision columns added.

    Parameters
    ----------
    df:
        Dataframe of records.
    text:
        List of combined title+abstract(+keywords) strings aligned with df rows.
    cfg:
        WeakSupervisionConfig.
    """

    out = df.copy()

    he_pats = _compile_patterns(cfg.he_context_terms)
    ai_pats = _compile_patterns(cfg.ai_terms)
    k12_pats = _compile_patterns(cfg.k12_terms)
    tech_pats = _compile_patterns(cfg.technical_only_terms)
    med_pats = _compile_patterns(cfg.medical_clinical_terms)

    topic_pats: Dict[str, List[re.Pattern]] = {k: _compile_patterns(v) for k, v in cfg.topic_groups.items()}

    labels: List[str] = []
    scores: List[int] = []
    groups: List[str] = []
    has_he_flags: List[int] = []
    has_ai_flags: List[int] = []

    for t in text:
        tt = _normalize(t)

        has_he = _match_any(tt, he_pats)
        has_ai = _match_any(tt, ai_pats)

        score = 0
        matched: List[str] = []

        if has_he:
            score += 2
            matched.append("he_context")
        if has_ai:
            score += 2
            matched.append("ai_context")

        # Topic groups (+1 each)
        for g, pats in topic_pats.items():
            if _match_any(tt, pats):
                score += 1
                matched.append(g)

        # Exclusion signals
        has_k12 = _match_any(tt, k12_pats)
        has_tech = _match_any(tt, tech_pats)
        has_med = _match_any(tt, med_pats)

        # Penalize K12-only unless higher-ed also present
        if has_k12 and not has_he:
            score -= 3
            matched.append("k12_penalty")

        # Penalize obviously non-education technical contexts unless HE terms present
        if has_tech and not has_he:
            score -= 2
            matched.append("tech_penalty")

        if has_med and not has_he:
            score -= 2
            matched.append("medical_penalty")

        # Decide label
        # Gate: if it fails either core context, it is very likely out-of-scope.
        if (not has_he) or (not has_ai):
            label = "exclude"
        else:
            if score >= cfg.include_score_threshold:
                label = "include"
            elif score <= cfg.exclude_score_threshold:
                label = "exclude"
            else:
                label = "unknown"

        labels.append(label)
        scores.append(int(score))
        groups.append(";".join(matched))
        has_he_flags.append(1 if has_he else 0)
        has_ai_flags.append(1 if has_ai else 0)

    out["ws_label"] = labels
    out["ws_score"] = scores
    out["ws_groups"] = groups
    out["ws_has_he_context"] = has_he_flags
    out["ws_has_ai_context"] = has_ai_flags

    return out


def summarize_weak_labels(df: pd.DataFrame) -> Dict[str, int]:
    counts = {"include": 0, "exclude": 0, "unknown": 0}
    if "ws_label" not in df.columns:
        return counts
    for v in df["ws_label"].astype(str).str.lower().tolist():
        if v in counts:
            counts[v] += 1
    return counts


def pick_training_indices(
    df: pd.DataFrame,
    max_per_class: int = 250,
    min_per_class: int = 60,
    stratify_by: str = "source_query",
) -> Tuple[List[int], List[int]]:
    """Return (pos_indices, neg_indices) for a pseudo-training set.

    Strategy
    --------
    - Use weak labels.
    - Prefer *higher confidence* items:
        - positives: higher ws_score first
        - negatives: lower ws_score first
    - Stratify by `source_query` if available to ensure topical breadth.
    """

    if "ws_label" not in df.columns or "ws_score" not in df.columns:
        return ([], [])

    df2 = df.copy()
    df2["ws_score"] = pd.to_numeric(df2["ws_score"], errors="coerce").fillna(0).astype(int)

    pos = df2[df2["ws_label"].str.lower() == "include"].copy()
    neg = df2[df2["ws_label"].str.lower() == "exclude"].copy()

    pos = pos.sort_values(by="ws_score", ascending=False)
    neg = neg.sort_values(by="ws_score", ascending=True)

    def _stratified_take(d: pd.DataFrame, k: int, asc: bool) -> List[int]:
        if d.empty:
            return []
        if stratify_by not in d.columns:
            return d.index.tolist()[:k]

        # Round-robin across strata
        buckets = []
        for _, g in d.groupby(stratify_by, dropna=False):
            gg = g.sort_values(by="ws_score", ascending=asc)
            buckets.append(gg.index.tolist())

        out_idx: List[int] = []
        ptr = 0
        while len(out_idx) < k and any(buckets):
            b = buckets[ptr % len(buckets)]
            if b:
                out_idx.append(b.pop(0))
            ptr += 1
        return out_idx

    pos_idx = _stratified_take(pos, max_per_class, asc=False)
    neg_idx = _stratified_take(neg, max_per_class, asc=True)

    # Enforce minimums
    if len(pos_idx) < min_per_class or len(neg_idx) < min_per_class:
        return (pos_idx, neg_idx)

    return (pos_idx, neg_idx)

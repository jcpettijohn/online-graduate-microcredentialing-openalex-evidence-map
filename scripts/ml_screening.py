"""ml_screening.py

Lightweight, dependency-minimal ML utilities for title/abstract screening.

Why this exists
---------------
Many literature-screening workflows become painful at 500–5,000 records.
However, in practice, a large share of records are clearly out-of-scope.

This module provides a *transparent* and *auditable* way to:

1) train a simple text classifier (TF–IDF + logistic regression via SGD),
2) triage a corpus into:
   - high-confidence include
   - high-confidence exclude
   - uncertain (needs human judgment)
3) report basic robustness signals (cross-val metrics, audit sampling math).

Design goals
------------
- **No heavy dependencies** beyond numpy/pandas already used elsewhere.
- **Auditable artifacts**: JSON reports + CSVs rather than opaque tooling.
- **High-recall friendly** defaults: better to over-include than to miss.

Important methodological note
-----------------------------
This is *screening assistance*, not a substitute for human judgment.
For credible use in a manuscript, you should:

- manually label a seed set,
- use conservative auto-exclusion thresholds, and
- audit a random sample of auto-exclusions to estimate false negatives.

"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


# -----------------------------
# Text processing
# -----------------------------


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "such",
    "that",
    "the",
    "their",
    "there",
    "these",
    "this",
    "to",
    "was",
    "were",
    "will",
    "with",
    "we",
    "our",
    "you",
    "your",
}


def tokenize(text: str) -> List[str]:
    """Tokenize into lowercase word tokens."""
    if not text:
        return []
    toks = [t.lower() for t in _WORD_RE.findall(text)]
    return [t for t in toks if t and t not in _STOPWORDS]


def make_ngrams(tokens: Sequence[str], ngram_max: int) -> List[str]:
    """Return unigrams + ... + ngram_max-grams as strings."""
    out: List[str] = []
    n = len(tokens)
    for k in range(1, max(1, ngram_max) + 1):
        if k == 1:
            out.extend(tokens)
        else:
            for i in range(0, n - k + 1):
                out.append("_".join(tokens[i : i + k]))
    return out


# -----------------------------
# TF-IDF vectorizer
# -----------------------------


@dataclass
class TfidfConfig:
    max_features: int = 20000
    min_df: int = 2
    ngram_max: int = 2


class TfidfVectorizer:
    """Very small TF–IDF vectorizer for screening use.

    Returns sparse vectors as dict[int, float] where int is a feature index.
    """

    def __init__(self, config: TfidfConfig):
        self.config = config
        self.vocab_: Dict[str, int] = {}
        self.idf_: np.ndarray | None = None
        self.n_docs_: int = 0

    def fit(self, texts: Sequence[str]) -> "TfidfVectorizer":
        self.n_docs_ = len(texts)
        df_counts: Dict[str, int] = {}

        for text in texts:
            tokens = tokenize(text)
            terms = set(make_ngrams(tokens, self.config.ngram_max))
            for term in terms:
                df_counts[term] = df_counts.get(term, 0) + 1

        # Apply min_df
        items = [(t, df) for t, df in df_counts.items() if df >= self.config.min_df]

        # Keep top max_features by df (then alpha for stability)
        items.sort(key=lambda x: (-x[1], x[0]))
        items = items[: self.config.max_features]

        self.vocab_ = {t: i for i, (t, _) in enumerate(items)}

        # IDF vector
        N = max(1, self.n_docs_)
        idf = np.zeros(len(self.vocab_), dtype=np.float64)
        for term, df in items:
            i = self.vocab_[term]
            # standard smooth IDF
            idf[i] = math.log((1.0 + N) / (1.0 + df)) + 1.0
        self.idf_ = idf
        return self

    def transform(self, texts: Sequence[str]) -> List[Dict[int, float]]:
        if self.idf_ is None:
            raise RuntimeError("Vectorizer not fit() yet")

        out: List[Dict[int, float]] = []
        for text in texts:
            tokens = tokenize(text)
            terms = make_ngrams(tokens, self.config.ngram_max)

            tf: Dict[int, float] = {}
            denom = float(len(terms)) if terms else 1.0
            for term in terms:
                if term not in self.vocab_:
                    continue
                idx = self.vocab_[term]
                tf[idx] = tf.get(idx, 0.0) + 1.0

            # tf-idf with length normalization
            vec: Dict[int, float] = {}
            for idx, count in tf.items():
                val = (count / denom) * float(self.idf_[idx])
                vec[idx] = val
            out.append(vec)
        return out


# -----------------------------
# Logistic regression (SGD)
# -----------------------------


@dataclass
class LogRegConfig:
    n_epochs: int = 30
    lr: float = 0.6
    l2: float = 0.0005
    seed: int = 42


@dataclass
class LogRegModel:
    weights: List[float]
    bias: float
    vectorizer: Dict[str, int]
    idf: List[float]
    config: Dict[str, float]


def _sigmoid(z: float) -> float:
    # stable sigmoid
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def train_logreg_sgd(
    X: Sequence[Dict[int, float]],
    y: Sequence[int],
    n_features: int,
    cfg: LogRegConfig,
) -> Tuple[np.ndarray, float]:
    """Train logistic regression via SGD on sparse TF-IDF vectors."""

    if len(X) != len(y):
        raise ValueError("X and y length mismatch")

    rng = random.Random(cfg.seed)

    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0

    # class weighting (high recall): upweight positives to reduce false negatives
    n_pos = sum(1 for v in y if v == 1)
    n_neg = sum(1 for v in y if v == 0)
    pos_weight = (n_neg / max(1, n_pos)) if n_pos else 1.0

    idxs = list(range(len(X)))

    lr0 = float(cfg.lr)

    for epoch in range(cfg.n_epochs):
        rng.shuffle(idxs)
        # mild decay for stability
        lr = lr0 / math.sqrt(1.0 + epoch)

        for i in idxs:
            xi = X[i]
            yi = y[i]

            z = b
            for j, v in xi.items():
                z += w[j] * v
            p = _sigmoid(float(z))

            # logistic loss gradient
            err = (p - yi)
            if yi == 1:
                err *= pos_weight

            # bias update
            b -= lr * err

            # weight update
            for j, v in xi.items():
                # L2 regularization gradient: l2 * w
                w[j] -= lr * (err * v + cfg.l2 * w[j])

    return w, b


def predict_proba(X: Sequence[Dict[int, float]], w: np.ndarray, b: float) -> List[float]:
    out: List[float] = []
    for xi in X:
        z = b
        for j, v in xi.items():
            z += float(w[j]) * float(v)
        out.append(_sigmoid(float(z)))
    return out


# -----------------------------
# Metrics + folds
# -----------------------------


@dataclass
class Metrics:
    n: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float


def confusion_from_probs(y_true: Sequence[int], probs: Sequence[float], threshold: float = 0.5) -> Metrics:
    tp = fp = tn = fn = 0
    for yt, p in zip(y_true, probs):
        pred = 1 if p >= threshold else 0
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 1:
            fp += 1
        elif yt == 0 and pred == 0:
            tn += 1
        elif yt == 1 and pred == 0:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return Metrics(
        n=len(y_true),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
    )


def kfold_split(n: int, k: int, seed: int = 42) -> List[Tuple[List[int], List[int]]]:
    """Return list of (train_idx, test_idx) folds."""
    if k <= 1:
        raise ValueError("k must be >= 2")
    idxs = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idxs)

    folds: List[List[int]] = [[] for _ in range(k)]
    for i, idx in enumerate(idxs):
        folds[i % k].append(idx)

    out: List[Tuple[List[int], List[int]]] = []
    all_set = set(range(n))
    for i in range(k):
        test = folds[i]
        train = sorted(list(all_set - set(test)))
        out.append((train, sorted(test)))
    return out


def cross_validate(
    texts: Sequence[str],
    labels: Sequence[int],
    tfidf_cfg: TfidfConfig,
    logreg_cfg: LogRegConfig,
    k: int = 5,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """K-fold CV with fold-specific vectorizers to avoid leakage."""

    n = len(texts)
    if n < 10:
        # CV isn't meaningful; return NaNs but keep pipeline running.
        return {
            "k": float(k),
            "precision_mean": float("nan"),
            "recall_mean": float("nan"),
            "f1_mean": float("nan"),
        }

    k_eff = min(k, max(2, n // 5))  # keep folds reasonably sized
    folds = kfold_split(n, k_eff, seed=logreg_cfg.seed)

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    for train_idx, test_idx in folds:
        tr_texts = [texts[i] for i in train_idx]
        te_texts = [texts[i] for i in test_idx]
        y_tr = [labels[i] for i in train_idx]
        y_te = [labels[i] for i in test_idx]

        vec = TfidfVectorizer(tfidf_cfg).fit(tr_texts)
        X_tr = vec.transform(tr_texts)
        X_te = vec.transform(te_texts)

        w, b = train_logreg_sgd(X_tr, y_tr, n_features=len(vec.vocab_), cfg=logreg_cfg)
        probs = predict_proba(X_te, w, b)
        m = confusion_from_probs(y_te, probs, threshold=threshold)

        precisions.append(m.precision)
        recalls.append(m.recall)
        f1s.append(m.f1)

    return {
        "k": float(k_eff),
        "precision_mean": float(np.nanmean(precisions)),
        "recall_mean": float(np.nanmean(recalls)),
        "f1_mean": float(np.nanmean(f1s)),
    }


# -----------------------------
# Audit math
# -----------------------------


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Upper bound for a binomial proportion.

    For k=0, uses the closed-form upper bound.

    This is useful when auditing auto-exclusions: if you sample n exclusions and
    find k actually-eligible items, this gives an upper bound on the false
    negative rate.
    """

    if n <= 0:
        return float("nan")

    if k == 0:
        return 1.0 - alpha ** (1.0 / n)

    # Generic case would require Beta inverse CDF. To keep dependencies light,
    # we approximate with Wilson upper bound (reasonable for audit reporting).
    return wilson_interval(k, n, alpha=alpha)[1]


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Wilson score interval for a proportion (k successes out of n)."""

    if n <= 0:
        return (float("nan"), float("nan"))

    # z for ~95%: 1.96 (hard-coded to avoid scipy)
    z = 1.96
    phat = k / n
    denom = 1 + (z * z) / n
    center = (phat + (z * z) / (2 * n)) / denom
    half = (z * math.sqrt((phat * (1 - phat) + (z * z) / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def as_jsonable(obj):
    """Convert dataclasses to dict recursively for JSON."""
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    return obj

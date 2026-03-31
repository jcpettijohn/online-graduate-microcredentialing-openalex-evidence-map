"""02_deduplicate_records.py

Deduplicate ingested citation records.

Why this script was updated
---------------------------
The earlier implementation performed an O(n^2) fuzzy-title comparison within
year windows. That is workable for a few hundred records, but it becomes
effectively unbounded for large OpenAlex corpora (tens of thousands of works).

This version keeps the method auditable while making it scale:

  1) Exact OpenAlex work-id match (if present)  -> duplicates
  2) Exact DOI match                             -> duplicates
  3) Exact normalized title + year match         -> duplicates
  4) Optional fuzzy title match with *blocking*  -> duplicates

Key improvements for large corpora
---------------------------------
* Uses a Union–Find (disjoint set union; DSU) to build clusters.
* Fuzzy matching is optional and, when enabled, is performed only *within
  blocks* (small candidate pools) to avoid global pairwise comparisons.
* Progress bars (tqdm) are shown for each stage so you can tell if the script
  is working or stalled.

Outputs
-------
- data/processed/records_deduped.csv            (one canonical record per cluster)
- data/processed/duplicates_map.csv             (each record_id -> canonical_record_id)
- data/processed/dedup_report.json

Usage (recommended for very large corpora)
-----------------------------------------
Fast (no fuzzy):
  python scripts/02_deduplicate_records.py --fast

Conservative fuzzy with blocking:
  python scripts/02_deduplicate_records.py --fuzzy --fuzzy-threshold 95

If you have >10k records and are in a hurry, start with --fast. In OpenAlex,
cross-query duplicates are usually captured by OpenAlex IDs and DOIs.

"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from rapidfuzz import fuzz
from tqdm import tqdm

from utils import (
    PROCESSED_DIR,
    clean_whitespace,
    ensure_dirs,
    hash_string,
    load_config,
    normalize_doi,
    normalize_title,
    parse_year,
    write_csv,
    write_json,
)


# -----------------------------
# Helpers
# -----------------------------


class DSU:
    """Disjoint Set Union (Union–Find) with path compression."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def normalize_openalex_id(val: Any) -> str:
    """Normalize OpenAlex work IDs (W... or https://openalex.org/W...)."""
    s = clean_whitespace(val)
    if not s:
        return ""
    s = s.strip()
    if "openalex.org/" in s:
        s = s.split("openalex.org/")[-1]
    # sometimes stored as URL with query params
    s = s.split("?")[0].split("#")[0]
    return s.strip()


def author_lastname_key(authors: str) -> str:
    """Best-effort first-author last name key (for blocking)."""
    s = clean_whitespace(authors).lower()
    if not s:
        return ""
    first = s.split(";")[0].strip()
    if not first:
        return ""
    parts = [p for p in first.replace(",", " ").split() if p]
    if not parts:
        return ""
    return parts[-1][:10]


STOPWORDS = {
    # articles/conjunctions/prepositions
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "in",
    "on",
    "for",
    "to",
    "with",
    "from",
    "by",
    "at",
    "into",
    "via",
    "toward",
    "towards",
    "using",
    # common academic boilerplate
    "study",
    "analysis",
    "approach",
    "case",
    "cases",
    "review",
    "systematic",
    "scoping",
    "integrative",
    "framework",
    "model",
    "models",
    "evidence",
}


def block_keys(
    title_norm: str,
    year_int: Optional[int],
    authors: str,
    year_tol: int,
    token_count: int,
) -> List[str]:
    """Generate blocking keys to restrict fuzzy comparisons.

    We intentionally generate *multiple* keys per record to allow a small year
    tolerance (e.g., 2023 vs 2024) without exploding comparisons.
    """

    title_norm = clean_whitespace(title_norm)
    if not title_norm:
        return []

    toks = [t for t in title_norm.split() if t]
    toks_ns = [t for t in toks if t not in STOPWORDS]
    use = toks_ns if len(toks_ns) >= 2 else toks

    # Ensure at least token_count elements
    base = [(use[i] if i < len(use) else "")[:10] for i in range(token_count)]
    authk = author_lastname_key(authors)
    base_str = "|".join(base + [authk])

    years: List[str]
    if year_int is None:
        years = ["na"]
    else:
        years = [str(year_int + d) for d in range(-year_tol, year_tol + 1)]

    return [f"{y}|{base_str}" for y in years]


@dataclass
class DedupConfig:
    # exact steps
    use_openalex_id: bool = True

    # fuzzy step
    fuzzy_enabled: bool = True
    fuzzy_title_threshold: int = 95
    max_year_difference_for_fuzzy_match: int = 1

    # fuzzy blocking
    fuzzy_block_token_count: int = 3
    fuzzy_block_size_limit: int = 250

    # safety fuse: if estimated comparisons exceed this, skip fuzzy unless forced
    fuzzy_max_total_comparisons: int = 2_500_000


def pick_canonical(rows: pd.DataFrame) -> pd.Series:
    """Pick a canonical record from a duplicate cluster.

    Heuristic: prefer having DOI, OpenAlex ID, longer abstract, longer title,
    and more filled fields.
    """

    def score(r: pd.Series) -> Tuple[int, int, int, int, int]:
        doi_score = 1 if clean_whitespace(r.get("doi", "")) else 0
        oa_score = 1 if clean_whitespace(r.get("openalex_id", "")) else 0
        abs_len = len(clean_whitespace(r.get("abstract", "")))
        title_len = len(clean_whitespace(r.get("title", "")))
        filled = sum(
            1
            for c in ["authors", "year", "url", "publication", "keywords"]
            if clean_whitespace(r.get(c, ""))
        )
        return (doi_score, oa_score, abs_len, title_len, filled)

    scored = rows.copy()
    scored["_score"] = scored.apply(score, axis=1)
    scored = scored.sort_values("_score", ascending=False)
    return scored.iloc[0].drop(labels=["_score"], errors="ignore")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infile",
        type=str,
        default=str(PROCESSED_DIR / "records_ingested.csv"),
        help="Input ingested CSV",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Skip fuzzy matching (recommended for very large corpora).",
    )
    parser.add_argument(
        "--fuzzy",
        action="store_true",
        help="Force-enable fuzzy matching (even if fast/size fuses would skip it).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    parser.add_argument(
        "--fuzzy-threshold",
        type=int,
        default=None,
        help="Override fuzzy title threshold (default from config.yaml).",
    )
    parser.add_argument(
        "--block-size-limit",
        type=int,
        default=None,
        help="Max block size for pairwise fuzzy comparisons (default from config.yaml).",
    )
    parser.add_argument(
        "--max-total-comparisons",
        type=int,
        default=None,
        help="Safety fuse: skip fuzzy if estimated comparisons exceed this (default from config.yaml).",
    )
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config()
    dcfg = DedupConfig(**(cfg.get("deduplication", {}) or {}))

    # CLI overrides
    if args.fuzzy_threshold is not None:
        dcfg.fuzzy_title_threshold = int(args.fuzzy_threshold)
    if args.block_size_limit is not None:
        dcfg.fuzzy_block_size_limit = int(args.block_size_limit)
    if args.max_total_comparisons is not None:
        dcfg.fuzzy_max_total_comparisons = int(args.max_total_comparisons)

    # Decide whether fuzzy runs
    if args.fast:
        dcfg.fuzzy_enabled = False
    if args.fuzzy:
        dcfg.fuzzy_enabled = True

    progress = not args.no_progress

    infile = Path(args.infile)
    if not infile.exists():
        raise SystemExit(f"Missing {infile}. Run scripts/01_ingest_records.py first.")

    t0 = time.time()
    df = pd.read_csv(infile, dtype=str).fillna("")
    n = int(df.shape[0])
    if n == 0:
        raise SystemExit(f"No rows found in {infile}.")

    # normalize fields used for matching (be defensive about missing columns)
    if "doi" in df.columns:
        df["doi_norm"] = df["doi"].apply(normalize_doi)
    else:
        df["doi_norm"] = ""

    if "title" in df.columns:
        df["title_norm"] = df["title"].apply(normalize_title)
    else:
        df["title_norm"] = ""
    df["title_hash"] = df["title_norm"].apply(lambda s: hash_string(s) if s else "")
    if "year" in df.columns:
        df["year_int"] = df["year"].apply(parse_year)
    else:
        df["year_int"] = None
    if "openalex_id" in df.columns:
        df["openalex_id_norm"] = df["openalex_id"].apply(normalize_openalex_id)
    else:
        df["openalex_id_norm"] = ""

    dsu = DSU(n)

    merges_by_stage: Dict[str, int] = {
        "openalex_id": 0,
        "doi": 0,
        "title_year": 0,
        "fuzzy": 0,
    }

    # -----------------------------
    # 0) OpenAlex ID exact
    # -----------------------------
    if dcfg.use_openalex_id and df["openalex_id_norm"].astype(str).str.len().sum() > 0:
        seen: Dict[str, int] = {}
        it = enumerate(df["openalex_id_norm"].tolist())
        for i, oid in tqdm(it, total=n, disable=not progress, desc="Exact dedup: OpenAlex ID"):
            if not oid:
                continue
            j = seen.get(oid)
            if j is None:
                seen[oid] = i
            else:
                if dsu.union(i, j):
                    merges_by_stage["openalex_id"] += 1

    # -----------------------------
    # 1) DOI exact
    # -----------------------------
    seen = {}
    it = enumerate(df["doi_norm"].tolist())
    for i, doi in tqdm(it, total=n, disable=not progress, desc="Exact dedup: DOI"):
        if not doi:
            continue
        j = seen.get(doi)
        if j is None:
            seen[doi] = i
        else:
            if dsu.union(i, j):
                merges_by_stage["doi"] += 1

    # -----------------------------
    # 2) Exact title+year
    # -----------------------------
    seen = {}
    # combine year with title hash to reduce memory
    years = df["year_int"].tolist()
    title_hashes = df["title_hash"].tolist()
    for i in tqdm(range(n), total=n, disable=not progress, desc="Exact dedup: title+year"):
        th = title_hashes[i]
        if not th:
            continue
        y = years[i] if years[i] is not None else "na"
        key = (th, y)
        j = seen.get(key)
        if j is None:
            seen[key] = i
        else:
            if dsu.union(i, j):
                merges_by_stage["title_year"] += 1

    # -----------------------------
    # 3) Optional fuzzy title (blocked)
    # -----------------------------
    fuzzy_skipped_reason: Optional[str] = None
    fuzzy_skipped_blocks: int = 0
    fuzzy_block_sizes: List[int] = []

    if dcfg.fuzzy_enabled:
        # Build representatives for current clusters
        root_to_rep: Dict[int, int] = {}
        for i in range(n):
            r = dsu.find(i)
            if r not in root_to_rep:
                root_to_rep[r] = i

        reps = list(root_to_rep.values())
        m = len(reps)

        # Build blocks (multiple keys per rep to allow year tolerance)
        blocks: Dict[str, List[int]] = defaultdict(list)
        for i in reps:
            title_norm = df.at[i, "title_norm"]
            y = df.at[i, "year_int"]
            authors = df.at[i, "authors"] if "authors" in df.columns else ""
            for k in block_keys(
                title_norm=title_norm,
                year_int=y,
                authors=authors,
                year_tol=dcfg.max_year_difference_for_fuzzy_match,
                token_count=dcfg.fuzzy_block_token_count,
            ):
                blocks[k].append(i)

        # De-duplicate indices within each block and compute comparison budget
        est_comparisons = 0
        for k, idxs in list(blocks.items()):
            uniq = sorted(set(idxs))
            blocks[k] = uniq
            size = len(uniq)
            if size >= 2:
                fuzzy_block_sizes.append(size)
                if size <= dcfg.fuzzy_block_size_limit:
                    est_comparisons += size * (size - 1) // 2

        if est_comparisons > dcfg.fuzzy_max_total_comparisons and not args.fuzzy:
            fuzzy_skipped_reason = (
                f"estimated_pairwise_comparisons_exceeded ({est_comparisons} > {dcfg.fuzzy_max_total_comparisons}). "
                "Re-run with --fuzzy to force, or lower block sizes with --block-size-limit."
            )
            dcfg.fuzzy_enabled = False
        else:
            checked_pairs: set[Tuple[int, int]] = set()

            def within_year(a: Any, b: Any) -> bool:
                if a is None or b is None:
                    return True
                try:
                    return abs(int(a) - int(b)) <= dcfg.max_year_difference_for_fuzzy_match
                except Exception:
                    return True

            block_items = [(k, v) for k, v in blocks.items() if len(v) >= 2]
            block_items.sort(key=lambda kv: len(kv[1]), reverse=True)

            pbar = tqdm(
                block_items,
                disable=not progress,
                desc=f"Fuzzy dedup (blocked, ~{est_comparisons:,} comparisons)",
            )

            for _, idxs in pbar:
                size = len(idxs)
                if size > dcfg.fuzzy_block_size_limit:
                    # Safety: skip very large blocks. These are usually generic titles.
                    fuzzy_skipped_blocks += 1
                    continue
                for a_pos in range(size):
                    i = idxs[a_pos]
                    ti = df.at[i, "title_norm"]
                    if not ti:
                        continue
                    yi = df.at[i, "year_int"]
                    for b_pos in range(a_pos + 1, size):
                        j = idxs[b_pos]
                        pair = (i, j) if i < j else (j, i)
                        if pair in checked_pairs:
                            continue
                        checked_pairs.add(pair)

                        yj = df.at[j, "year_int"]
                        if not within_year(yi, yj):
                            continue
                        tj = df.at[j, "title_norm"]
                        if not tj:
                            continue
                        score = fuzz.token_set_ratio(ti, tj)
                        if score >= dcfg.fuzzy_title_threshold:
                            if dsu.union(i, j):
                                merges_by_stage["fuzzy"] += 1
                if progress:
                    pbar.set_postfix({"merges": merges_by_stage["fuzzy"], "skipped": fuzzy_skipped_blocks})

    # -----------------------------
    # Build clusters + canonical rows
    # -----------------------------
    clusters: Dict[int, List[int]] = defaultdict(list)
    for i in tqdm(range(n), total=n, disable=not progress, desc="Finalize clusters"):
        clusters[dsu.find(i)].append(i)

    canonical_rows: List[pd.Series] = []
    canonical_id_for_root: Dict[int, str] = {}

    # pick canonical per cluster
    for root, idxs in tqdm(
        clusters.items(),
        total=len(clusters),
        disable=not progress,
        desc="Select canonical records",
    ):
        cluster_df = df.loc[idxs]
        canon = pick_canonical(cluster_df)
        canon_id = canon.get("record_id", "")
        canonical_rows.append(canon)
        canonical_id_for_root[root] = str(canon_id)

    canon_df = pd.DataFrame(canonical_rows)

    # duplicates map (row-wise; record_id may repeat across rows; that's OK)
    dup_map_rows = []
    for root, idxs in clusters.items():
        canon_id = canonical_id_for_root[root]
        for i in idxs:
            dup_map_rows.append({
                "record_id": df.at[i, "record_id"],
                "canonical_record_id": canon_id,
            })

    dup_map = pd.DataFrame(dup_map_rows)

    # Remove helper cols from canon_df
    helper_cols = [
        c
        for c in [
            "doi_norm",
            "title_norm",
            "title_hash",
            "year_int",
            "openalex_id_norm",
        ]
        if c in canon_df.columns
    ]
    canon_df = canon_df.drop(columns=helper_cols, errors="ignore")

    out_deduped = PROCESSED_DIR / "records_deduped.csv"
    out_map = PROCESSED_DIR / "duplicates_map.csv"
    out_report = PROCESSED_DIR / "dedup_report.json"

    write_csv(out_deduped, canon_df)
    write_csv(out_map, dup_map)

    # diagnostics
    block_hist = dict(Counter(fuzzy_block_sizes).most_common(15)) if fuzzy_block_sizes else {}
    report = {
        "input_records": int(n),
        "deduped_records": int(canon_df.shape[0]),
        "duplicates_removed": int(n - canon_df.shape[0]),
        "merges_by_stage": merges_by_stage,
        "config": {
            "use_openalex_id": dcfg.use_openalex_id,
            "fuzzy_enabled": bool(dcfg.fuzzy_enabled),
            "fuzzy_title_threshold": int(dcfg.fuzzy_title_threshold),
            "max_year_difference_for_fuzzy_match": int(dcfg.max_year_difference_for_fuzzy_match),
            "fuzzy_block_token_count": int(dcfg.fuzzy_block_token_count),
            "fuzzy_block_size_limit": int(dcfg.fuzzy_block_size_limit),
            "fuzzy_max_total_comparisons": int(dcfg.fuzzy_max_total_comparisons),
        },
        "fuzzy": {
            "estimated_comparisons": int(locals().get("est_comparisons", 0)),
            "skipped_blocks": int(fuzzy_skipped_blocks),
            "skipped_reason": fuzzy_skipped_reason or "",
            "block_size_histogram_top": block_hist,
        },
        "runtime_seconds": round(time.time() - t0, 3),
    }
    write_json(out_report, report)

    print(f"Wrote {out_deduped} ({canon_df.shape[0]} unique records)")
    print(f"Wrote {out_map}")
    print(f"Wrote {out_report}")


if __name__ == "__main__":
    main()

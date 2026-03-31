"""00_fetch_openalex.py

Programmatically retrieve bibliographic records from the **OpenAlex** API and
write them as a normalized CSV into `data/raw/` so the rest of the screening
pipeline can run end-to-end without manual database exports.

Why this script exists
----------------------
The main pipeline (01–08) expects RIS/CSV/BibTeX exports in `data/raw/`.
If that folder is empty, ingestion fails.

Many proprietary bibliographic databases (e.g., Scopus, Web of Science, IEEE)
require institutional subscriptions and/or API keys. **OpenAlex** is an open
bibliographic index with an API that can be used for a transparent, auditable
retrieval step.

Important: Boolean database search strings do **not** translate cleanly to
OpenAlex's `search=` parameter.

- Library databases support rich Boolean logic (AND/OR, parentheses, wildcards).
- OpenAlex `search` behaves more like a keyword query.

If you pass a long Boolean string and simply strip operators, you often create a
query that is *too restrictive* (effectively requiring every synonym), yielding
zero results.

This script therefore supports:

1) **Explicit queries** via `--query` (repeatable), and
2) **Auto query generation** from the project's Boolean string in `config.yaml`.

What it does
------------
1) Runs one or more keyword searches against OpenAlex Works.
2) Applies simple filters (date range, language, type).
3) Reconstructs abstracts (OpenAlex stores an inverted index).
4) Deduplicates across queries (OpenAlex id, DOI, and title+year heuristics).
5) Writes a CSV export with columns compatible with `scripts/01_ingest_records.py`.
6) Writes a JSON search log to `outputs/openalex_search_log.json`.

Usage (recommended)
-------------------
Explicit multi-query retrieval (note: OpenAlex works are commonly `type=article`):

  python scripts/00_fetch_openalex.py \
    --mailto "you@university.edu" \
    --query '"generative AI" "higher education"' \
    --query 'ChatGPT "higher education"' \
    --query '"learning analytics" "higher education" online' \
    --from-date 2013-01-01 --to-date 2025-12-31 \
    --types article \
    --max-records 700

Auto-generate queries from `config.yaml`:

  python scripts/00_fetch_openalex.py \
    --mailto "you@university.edu" \
    --auto \
    --from-date 2013-01-01 --to-date 2025-12-31 \
    --max-records 700

Then run the normal pipeline:

  python scripts/01_ingest_records.py
  python scripts/02_deduplicate_records.py
  python scripts/03_prepare_title_abstract_screening.py

Notes
-----
- OpenAlex recommends supplying a `mailto` parameter.
- This script is intentionally conservative: it captures core metadata and keeps
  OpenAlex-specific fields (e.g., openalex_id) as extra columns.

"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from utils import (
    OUTPUTS_DIR,
    RAW_DIR,
    clean_whitespace,
    ensure_dirs,
    load_config,
    normalize_doi,
    normalize_title,
    now_iso,
    write_json,
)


OPENALEX_BASE = "https://api.openalex.org/works"


def abstract_from_inverted_index(inv: Any) -> str:
    """Reconstruct OpenAlex abstract from an inverted index."""

    if not isinstance(inv, dict) or not inv:
        return ""

    max_pos = -1
    for positions in inv.values():
        if not isinstance(positions, list):
            continue
        for p in positions:
            if isinstance(p, int) and p > max_pos:
                max_pos = p

    if max_pos < 0:
        return ""

    tokens = [""] * (max_pos + 1)
    for word, positions in inv.items():
        if not isinstance(positions, list):
            continue
        for p in positions:
            if isinstance(p, int) and 0 <= p <= max_pos:
                tokens[p] = str(word)

    return clean_whitespace(" ".join([t for t in tokens if t]))


def safe_get(d: Dict[str, Any], *path: str, default: Any = "") -> Any:
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
        if cur is None:
            return default
    return cur


def fetch_openalex_page(params: Dict[str, str], user_agent: str) -> Dict[str, Any]:
    # `safe` keeps OpenAlex filter syntax readable.
    url = f"{OPENALEX_BASE}?{urlencode(params, safe=':,|()')}"
    req = Request(url, headers={"User-Agent": user_agent})
    with urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _unquote(t: str) -> str:
    t = clean_whitespace(t)
    if t.startswith('"') and t.endswith('"') and len(t) >= 2:
        return t[1:-1]
    return t


_STEM_FIX = {
    "universit": "university",
    "literac": "literacy",
    "microcredential": "microcredential",
    "pathway": "pathway",
    "recommender": "recommender",
}


def sanitize_term(t: str) -> str:
    """Convert Boolean/wildcard-ish terms into plain OpenAlex-friendly tokens."""

    t = clean_whitespace(t)
    if not t:
        return ""

    was_quoted = t.startswith('"') and t.endswith('"')
    inner = t[1:-1] if was_quoted and len(t) >= 2 else t

    # Remove wildcard chars commonly used in library DBs.
    inner = inner.replace("*", "")

    # Normalize hyphen variants (human--AI, human–AI, human-AI)
    inner = inner.replace("–", " ").replace("—", " ").replace("--", " ").replace("-", " ")

    inner = clean_whitespace(inner)
    if not inner:
        return ""

    # Fix common stems after wildcard removal.
    low = inner.lower()
    if low in _STEM_FIX:
        inner = _STEM_FIX[low]

    # If it's a multi-word phrase, wrap in quotes for better matching.
    if was_quoted or (" " in inner):
        return f'"{inner}"'

    return inner


def dedupe_query_list(queries: List[str]) -> List[str]:
    """De-duplicate query strings (case-insensitive) while preserving order.

    This helper is intentionally small and local to this script so that
    `00_fetch_openalex.py` can be run standalone.
    """

    seen: set[str] = set()
    out: List[str] = []
    for q in queries:
        q2 = clean_whitespace(q)
        if not q2:
            continue
        k = q2.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(q2)
    return out


def parse_top_level_boolean_groups(boolean_q: str) -> List[List[str]]:
    """Extract ( ... ) groups from a simple Boolean query.

    This is a pragmatic parser for strings of the form:

      (A OR B OR C) AND (D OR E) AND (F OR G ...)

    If the query doesn't match this pattern, returns [].
    """

    q = clean_whitespace(boolean_q)
    if not q:
        return []

    # Find top-level (...) groups (no nested parentheses expected in our config).
    groups = re.findall(r"\(([^()]*)\)", q)
    out: List[List[str]] = []
    for g in groups:
        parts = re.split(r"\s+OR\s+", g, flags=re.IGNORECASE)
        terms = [clean_whitespace(p) for p in parts if clean_whitespace(p)]
        out.append(terms)
    return out


def auto_queries_from_config(cfg: Dict[str, Any]) -> List[str]:
    """Generate a *small* set of OpenAlex keyword queries from config.yaml.

    Goal: avoid the failure mode where OR-groups get collapsed into an
    AND-style keyword query that returns zero results.

    Strategy:
    - Use the Boolean string to extract AI terms, context terms, and topic terms.
    - Build a *union* of several short, high-recall queries.

    This is not mathematically equivalent to the Boolean query (OpenAlex doesn't
    support the same syntax), but it is auditable and tends to retrieve a usable
    screening corpus.
    """

    boolean_q = clean_whitespace(safe_get(cfg, "review", "core_boolean_search_string", default=""))
    groups = parse_top_level_boolean_groups(boolean_q)
    if len(groups) < 2:
        # Fallback: a conservative default.
        return [
            '"generative AI" "higher education"',
            'ChatGPT "higher education"',
            '"large language model" "higher education"',
            '"learning analytics" "higher education" online',
        ]

    ai_terms = [sanitize_term(t) for t in groups[0]]
    ctx_terms = [sanitize_term(t) for t in groups[1]]
    topic_terms = [sanitize_term(t) for t in groups[2]] if len(groups) >= 3 else []

    # Pick anchors.
    ctx_primary = next((t for t in ctx_terms if _unquote(t).lower() == "higher education"), '"higher education"')
    ctx_online = next(
        (
            t
            for t in ctx_terms
            if _unquote(t).lower() in {"online learning", "distance education"}
        ),
        "online",
    )

    # Prefer these AI terms if available.
    preferred_ai = [
        "generative ai",
        "chatgpt",
        "large language model",
        "learning analytics",
        "recommender",
        "artificial intelligence",
    ]
    ai_by_pref: List[str] = []
    ai_seen = set()
    for pref in preferred_ai:
        for t in ai_terms:
            if _unquote(t).lower() == pref and t not in ai_seen:
                ai_by_pref.append(t)
                ai_seen.add(t)

    # Include remaining (if any), but keep list bounded.
    for t in ai_terms:
        if t and t not in ai_seen:
            ai_by_pref.append(t)
            ai_seen.add(t)

    ai_by_pref = ai_by_pref[:8]  # keep manageable

    # Topic clusters (use what exists; fall back to canonical tokens).
    topic_pool = {_unquote(t).lower() for t in topic_terms if t}

    def cluster(*cands: str, max_terms: int = 2) -> str:
        chosen = [c for c in cands if c in topic_pool]
        if not chosen:
            chosen = list(cands)
        chosen = chosen[:max_terms]
        return " ".join([sanitize_term(c) for c in chosen])

    clusters = {
        "integrity": cluster("integrity", "assessment"),
        "care": cluster("mentoring", "advising"),
        "ethics": cluster("privacy", "ethics", "fairness"),
        "pathways": cluster("microcredential", "pathway"),
        "literacy": cluster("literacy", "agency", "human ai"),
    }

    # Build query list.
    queries: List[str] = []

    # 1) Broad base queries (AI term + HE)
    for ai in ai_by_pref:
        queries.append(clean_whitespace(f"{ai} {ctx_primary}"))

    # 2) Online/distance variants (AI term + HE + online)
    for ai in ai_by_pref:
        queries.append(clean_whitespace(f"{ai} {ctx_primary} {ctx_online}"))

    # 3) Targeted topic variants using a smaller AI core (reduce request volume)
    ai_core = [
        t
        for t in ai_by_pref
        if _unquote(t).lower() in {"generative ai", "chatgpt", "large language model", "learning analytics", "recommender"}
    ]
    ai_core = ai_core[:5]

    for ai in ai_core:
        for cluster_name, cluster_terms in clusters.items():
            if not cluster_terms:
                continue
            queries.append(clean_whitespace(f"{ai} {ctx_primary} {cluster_terms}"))

    # De-dup while preserving order.
    seen = set()
    final: List[str] = []
    for q in queries:
        q2 = clean_whitespace(q)
        if not q2:
            continue
        if q2.lower() in seen:
            continue
        seen.add(q2.lower())
        final.append(q2)

    return final


@dataclass
class QueryRunLog:
    query: str
    openalex_total_hits: Optional[int]
    retrieved_unique: int


@dataclass
class OpenAlexSearchLog:
    retrieved_at_utc: str
    queries: List[QueryRunLog]
    filters: str
    per_page: int
    max_records: int
    max_per_query: int
    total_unique_retrieved: int
    notes: str


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mailto",
        type=str,
        required=True,
        help="Contact email to pass to OpenAlex as `mailto=` (recommended by OpenAlex).",
    )
    parser.add_argument(
        "--query",
        type=str,
        action="append",
        default=[],
        help=(
            "Keyword search string for OpenAlex 'search' parameter. "
            "Repeat --query to run multiple searches and union results. "
            "If omitted, use --auto to generate queries from config.yaml."
        ),
    )
    parser.add_argument(
        "--pack",
        type=str,
        action="append",
        default=[],
        help=(
            "Name of a query pack defined in config.yaml under openalex.query_packs. "
            "Repeat --pack to combine multiple packs."
        ),
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Auto-generate a query set from config.yaml's Boolean string.",
    )
    parser.add_argument(
        "--from-date",
        type=str,
        default="2013-01-01",
        help="Lower bound (inclusive) for publication date, YYYY-MM-DD.",
    )
    parser.add_argument(
        "--to-date",
        type=str,
        default="2025-12-31",
        help="Upper bound (inclusive) for publication date, YYYY-MM-DD.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Language code filter (default: en).",
    )
    parser.add_argument(
        "--types",
        type=str,
        default="article",
        help=(
            "OpenAlex work types (pipe-separated) to include. "
            "For most peer-reviewed journal and conference papers in OpenAlex, use `article`. "
            "To include preprints, you might use `article|preprint` (depending on OpenAlex coverage). "
            "To disable type filtering, pass --types any."
        ),
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=200,
        help="OpenAlex per-page (max 200).",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=700,
        help="Stop after retrieving this many *unique* records.",
    )
    parser.add_argument(
        "--max-per-query",
        type=int,
        default=250,
        help="Cap *unique* records contributed by any single query (prevents one broad query from dominating).",
    )
    parser.add_argument(
        "--outfile",
        type=str,
        default="",
        help="Optional output CSV path. Default writes to data/raw/openalex_YYYYMMDD.csv",
    )
    parser.add_argument(
        "--logfile",
        type=str,
        default="",
        help=(
            "Optional output JSON log path. Default writes to outputs/openalex_search_log_<outfile_stem>.json"
        ),
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Seconds to sleep between requests (politeness / rate limiting).",
    )
    args = parser.parse_args()

    ensure_dirs()

    cfg = load_config()
    queries: List[str] = [clean_whitespace(q) for q in (args.query or []) if clean_whitespace(q)]

    # Optionally load named query packs from config.yaml (openalex.query_packs)
    packs = getattr(args, "pack", None) or []
    if packs:
        pack_map = (cfg.get("openalex") or {}).get("query_packs") or {}
        for name in packs:
            name = clean_whitespace(name)
            if not name:
                continue
            if name not in pack_map:
                raise SystemExit(
                    f"Unknown --pack '{name}'. Define it under openalex.query_packs in config.yaml."
                )
            pack_queries = pack_map.get(name) or []
            if not isinstance(pack_queries, list) or not pack_queries:
                raise SystemExit(
                    f"Pack '{name}' exists but is empty. Fill openalex.query_packs.{name} in config.yaml."
                )
            queries.extend([clean_whitespace(q) for q in pack_queries if clean_whitespace(q)])

    # Auto-generate a query set from the Boolean string in config.yaml (review.core_boolean_search_string)
    if args.auto or not queries:
        queries.extend(auto_queries_from_config(cfg))

    # De-duplicate query strings (case-insensitive) while preserving order.
    queries = dedupe_query_list(queries)

    # Guardrail: never run with an empty query list.
    if not queries:
        raise SystemExit(
            "No queries specified. Pass --query (repeatable), use --pack, or run with --auto (and ensure config.yaml has a Boolean string)."
        )

    per_page = max(1, min(int(args.per_page), 200))

    # Filters: keep simple + explicit.
    filters = [
        f"from_publication_date:{args.from_date}",
        f"to_publication_date:{args.to_date}",
        f"language:{args.language}",
    ]

    # OpenAlex work `type` values are things like: article, book, preprint...
    # Allow `--types any` to disable type filtering.
    types_arg = clean_whitespace(str(args.types or ""))
    if types_arg and types_arg.lower() not in {"any", "all", "*"}:
        filters.append(f"type:{types_arg}")

    filter_str = ",".join(filters)

    # Default output filename includes the run date for auditability.
    if args.outfile:
        out_csv = Path(args.outfile)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        out_csv = RAW_DIR / f"openalex_{stamp}.csv"

    user_agent = f"mosaic_screening_pipeline/0.3 (mailto:{args.mailto})"

    # Global dedup keys.
    seen_openalex_ids: set[str] = set()
    seen_dois: set[str] = set()
    seen_title_year: set[str] = set()

    records: List[Dict[str, Any]] = []
    query_logs: List[QueryRunLog] = []

    for q in queries:
        if len(records) >= args.max_records:
            break

        cursor = "*"
        retrieved_this_query = 0
        openalex_total_hits: Optional[int] = None

        while cursor and len(records) < args.max_records and retrieved_this_query < args.max_per_query:
            params = {
                "search": q,
                "filter": filter_str,
                "per-page": str(per_page),
                "cursor": cursor,
                "mailto": args.mailto,
            }

            try:
                data = fetch_openalex_page(params, user_agent=user_agent)
            except Exception as e:
                raise SystemExit(f"OpenAlex request failed for query={q!r}: {e}")

            meta = data.get("meta", {}) if isinstance(data, dict) else {}
            if openalex_total_hits is None and isinstance(meta, dict):
                try:
                    openalex_total_hits = int(meta.get("count")) if meta.get("count") is not None else None
                except Exception:
                    openalex_total_hits = None

            results = data.get("results", []) if isinstance(data, dict) else []
            if not isinstance(results, list) or not results:
                break

            for w in results:
                if retrieved_this_query >= args.max_per_query or len(records) >= args.max_records:
                    break
                if not isinstance(w, dict):
                    continue

                openalex_id = clean_whitespace(w.get("id", ""))
                title = clean_whitespace(w.get("title", ""))
                year = w.get("publication_year", "")
                doi_norm = normalize_doi(w.get("doi", ""))

                title_key = f"{normalize_title(title)}|{year or ''}"

                if openalex_id and openalex_id in seen_openalex_ids:
                    continue
                if doi_norm and doi_norm in seen_dois:
                    continue
                if title_key in seen_title_year:
                    continue

                abstract = abstract_from_inverted_index(w.get("abstract_inverted_index"))
                url = clean_whitespace(safe_get(w, "primary_location", "landing_page_url", default=""))
                if not url:
                    url = openalex_id

                # authors
                authorships = w.get("authorships", [])
                authors: List[str] = []
                if isinstance(authorships, list):
                    for a in authorships:
                        name = clean_whitespace(safe_get(a, "author", "display_name", default=""))
                        if name:
                            authors.append(name)
                authors_str = "; ".join(authors)

                # keywords / concepts
                kw_list: List[str] = []
                if isinstance(w.get("keywords"), list):
                    for k in w.get("keywords", []):
                        if isinstance(k, dict):
                            kw = clean_whitespace(k.get("display_name", ""))
                            if kw:
                                kw_list.append(kw)

                if not kw_list and isinstance(w.get("concepts"), list):
                    concepts = [c for c in w.get("concepts", []) if isinstance(c, dict)]
                    concepts = sorted(concepts, key=lambda c: float(c.get("score", 0.0)), reverse=True)
                    for c in concepts[:8]:
                        cn = clean_whitespace(c.get("display_name", ""))
                        if cn:
                            kw_list.append(cn)

                keywords = "; ".join(kw_list)

                publication = clean_whitespace(safe_get(w, "primary_location", "source", "display_name", default=""))
                work_type = clean_whitespace(w.get("type", ""))

                records.append(
                    {
                        "type": work_type,
                        "title": title,
                        "abstract": abstract,
                        "year": str(year) if year is not None else "",
                        "authors": authors_str,
                        "doi": doi_norm,
                        "url": url,
                        "keywords": keywords,
                        "publication": publication,
                        "source_query": q,
                        # extras for traceability
                        "openalex_id": openalex_id,
                        "cited_by_count": str(w.get("cited_by_count", "")),
                    }
                )

                if openalex_id:
                    seen_openalex_ids.add(openalex_id)
                if doi_norm:
                    seen_dois.add(doi_norm)
                seen_title_year.add(title_key)

                retrieved_this_query += 1

            cursor = None
            if isinstance(meta, dict):
                cursor = meta.get("next_cursor")

            time.sleep(max(0.0, float(args.sleep)))

        query_logs.append(
            QueryRunLog(
                query=q,
                openalex_total_hits=openalex_total_hits,
                retrieved_unique=retrieved_this_query,
            )
        )

    if not records:
        raise SystemExit(
            "No records retrieved from OpenAlex. Try removing restrictive terms, expanding the date range, "
            "or explicitly passing a broader --query."
        )

    df = pd.DataFrame(records).fillna("")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    log = OpenAlexSearchLog(
        retrieved_at_utc=now_iso(),
        queries=query_logs,
        filters=filter_str,
        per_page=per_page,
        max_records=int(args.max_records),
        max_per_query=int(args.max_per_query),
        total_unique_retrieved=int(df.shape[0]),
        notes=(
            "OpenAlex API retrieval. This corpus is intended for transparent screening. "
            "If you also use licensed databases, store their exports in data/raw/ and re-run scripts/01_ingest_records.py "
            "to merge sources."
        ),
    )
    # Write a per-run JSON log (useful for audit trails / appendices).
    if args.logfile:
        log_path = Path(args.logfile)
    else:
        log_path = OUTPUTS_DIR / f"openalex_search_log_{out_csv.stem}.json"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(log_path, asdict(log))

    print(f"Wrote {out_csv} ({df.shape[0]} unique records)")
    print(f"Wrote {log_path}")


if __name__ == "__main__":
    main()

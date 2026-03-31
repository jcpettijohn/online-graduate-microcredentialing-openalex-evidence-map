"""01_ingest_records.py

Combine exported citations from multiple databases into a single, normalized CSV.

Input
-----
Place exports into:
  data/raw/

Supported formats (best-effort):
- RIS (.ris)  [preferred]
- CSV/TSV (.csv, .tsv)
- BibTeX (.bib) [optional; requires `bibtexparser`]

Output
------
- data/processed/records_ingested.csv
- data/processed/ingest_report.json

Notes
-----
This script is intentionally conservative: it tries to keep as much raw metadata
as possible while standardizing core fields (title, abstract, year, authors, doi).

"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

from utils import (
    PROCESSED_DIR,
    RAW_DIR,
    ensure_dirs,
    first_author,
    load_config,
    make_record_id,
    normalize_columns,
    normalize_doi,
    parse_year,
    read_csv_flexible,
    write_csv,
    write_json,
    clean_whitespace,
)


def parse_ris(path: Path) -> pd.DataFrame:
    """Parse a RIS file into a DataFrame.

    This is a minimal RIS parser that handles the most common tags.
    It is sufficient for typical exports from Scopus, WoS, ERIC, IEEE, ACM, Zotero.
    """

    records: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}

    def _commit() -> None:
        nonlocal current
        if current:
            records.append(current)
            current = {}

    # Tag format: 'TY  - JOUR'
    tag_re = re.compile(r"^([A-Z0-9]{2})\s{0,2}-\s?(.*)$")

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue

            m = tag_re.match(line)
            if not m:
                # continuation line: append to last field if possible
                if current.get("_last_tag"):
                    last = current["_last_tag"]
                    current[last] = clean_whitespace(current.get(last, "") + " " + line.strip())
                continue

            tag, value = m.group(1), m.group(2)
            value = value.strip()

            if tag == "TY":
                _commit()
                current["type"] = value
            elif tag == "ER":
                # End of record. Commit and skip any further processing on this line.
                _commit()
                continue
            elif tag in {"TI", "T1"}:
                current["title"] = clean_whitespace(value)
            elif tag in {"AB", "N2"}:
                current["abstract"] = clean_whitespace(value)
            elif tag in {"AU", "A1"}:
                # multiple authors
                current.setdefault("authors", [])
                current["authors"].append(clean_whitespace(value))
            elif tag in {"PY", "Y1"}:
                current["year"] = clean_whitespace(value)
            elif tag in {"DO"}:
                current["doi"] = clean_whitespace(value)
            elif tag in {"UR"}:
                current["url"] = clean_whitespace(value)
            elif tag in {"KW"}:
                current.setdefault("keywords", [])
                current["keywords"].append(clean_whitespace(value))
            elif tag in {"JO", "JF", "JA", "T2"}:
                current["publication"] = clean_whitespace(value)
            else:
                # store other tags as-is (namespaced)
                current[f"ris_{tag}"] = clean_whitespace(value)

            current["_last_tag"] = {
                "TI": "title",
                "T1": "title",
                "AB": "abstract",
                "N2": "abstract",
                "JO": "publication",
                "JF": "publication",
                "JA": "publication",
                "T2": "publication",
            }.get(tag, current.get("_last_tag"))

    # clean up
    out = pd.DataFrame(records)
    if out.empty:
        return out

    # coerce list fields
    for col in ["authors", "keywords"]:
        if col in out.columns:
            out[col] = out[col].apply(lambda x: "; ".join(x) if isinstance(x, list) else clean_whitespace(x))
        else:
            out[col] = ""

    # ensure key cols exist
    for col in ["title", "abstract", "year", "doi", "url", "publication", "type"]:
        if col not in out.columns:
            out[col] = ""

    # internal helper column should not leak into the final dataset
    if "_last_tag" in out.columns:
        out = out.drop(columns=["_last_tag"], errors="ignore")

    return out


def ingest_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".ris":
        df = parse_ris(path)
    elif suffix in {".csv", ".tsv"}:
        df_raw = read_csv_flexible(path)
        df = normalize_columns(df_raw)
    elif suffix == ".bib":
        try:
            import bibtexparser  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "BibTeX ingestion requires `bibtexparser` (pip install bibtexparser)."
            ) from e

        with path.open("r", encoding="utf-8", errors="ignore") as f:
            bib = bibtexparser.load(f)

        rows: List[Dict[str, Any]] = []
        for entry in bib.entries:
            rows.append(
                {
                    "type": entry.get("ENTRYTYPE", ""),
                    "title": entry.get("title", ""),
                    "abstract": entry.get("abstract", ""),
                    "year": entry.get("year", ""),
                    "authors": entry.get("author", ""),
                    "doi": entry.get("doi", ""),
                    "url": entry.get("url", ""),
                    "keywords": entry.get("keywords", ""),
                    "publication": entry.get("journal", entry.get("booktitle", "")),
                }
            )
        df = pd.DataFrame(rows)
    else:
        raise ValueError(f"Unsupported file type: {path.name}")

    # ensure strings (avoid pandas NaN -> "nan" strings)
    df = df.fillna("").astype(str)

    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=str(RAW_DIR),
        help="Directory containing raw export files",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        help=(
            "Optional: include ONLY these filenames (basename match). "
            "Can be provided multiple times. Example: --include openalex_genai_2022_2025.csv"
        ),
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help=(
            "Optional: exclude these filenames (basename match). "
            "Can be provided multiple times. Example: --exclude openalex_smoketest.csv"
        ),
    )
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config()

    raw_dir = Path(args.raw_dir)
    files = sorted(
        [
            p
            for p in raw_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".ris", ".csv", ".tsv", ".bib"}
        ]
    )

    # Optional file filtering to avoid double-counting when the raw_dir contains
    # multiple exports from iterative runs.
    include_set = {s.strip() for s in (args.include or []) if str(s).strip()}
    exclude_set = {s.strip() for s in (args.exclude or []) if str(s).strip()}
    if include_set:
        files = [p for p in files if p.name in include_set]
    if exclude_set:
        files = [p for p in files if p.name not in exclude_set]

    if not files:
        raise SystemExit(
            f"No export files found in {raw_dir} after applying include/exclude filters. "
            "Put RIS/CSV exports into data/raw/ (or adjust --include/--exclude) and re-run."
        )

    all_rows: List[pd.DataFrame] = []
    report: Dict[str, Any] = {
        "raw_dir": str(raw_dir),
        "files": [],
    }

    for p in files:
        df = ingest_file(p)

        # add provenance columns
        df["source_file"] = p.name
        # database inferred from filename prefix (e.g., 'scopus_2026-01-01.ris')
        df["database"] = p.stem.split("_")[0].strip().title()

        # normalize core fields
        df["doi"] = df["doi"].apply(normalize_doi)
        df["year"] = df["year"].apply(parse_year)

        # record_id
        df["record_id"] = df.apply(
            lambda r: make_record_id(
                title=r.get("title", ""),
                year=r.get("year"),
                doi=r.get("doi", ""),
                first_author=first_author(r.get("authors", "")),
            ),
            axis=1,
        )

        all_rows.append(df)
        report["files"].append(
            {
                "file": p.name,
                "rows": int(df.shape[0]),
                "columns": list(df.columns),
            }
        )

    combined = pd.concat(all_rows, ignore_index=True)

    # stable column order
    preferred = [
        "record_id",
        "database",
        "source_file",
        "type",
        "title",
        "abstract",
        "authors",
        "year",
        "doi",
        "url",
        "keywords",
        "publication",
    ]
    cols = preferred + [c for c in combined.columns if c not in preferred]
    combined = combined[cols]

    out_csv = PROCESSED_DIR / "records_ingested.csv"
    out_report = PROCESSED_DIR / "ingest_report.json"

    write_csv(out_csv, combined)
    write_json(out_report, report)

    print(f"Wrote {out_csv} ({combined.shape[0]} records)")
    print(f"Wrote {out_report}")


if __name__ == "__main__":
    main()

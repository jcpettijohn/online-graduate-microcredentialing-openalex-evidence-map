"""Utility functions for the OpenAlex evidence-map screening + PRISMA pipeline.

The intent is to keep the workflow lightweight and auditable:
- ingest exports from multiple databases
- normalize fields into a common schema
- deduplicate
- support title/abstract and full-text screening (spreadsheet or CLI)
- compute PRISMA counts and generate a LaTeX/TikZ flow diagram snippet

All intermediate artifacts are stored as CSV/JSON so decisions can be audited.

Path handling (important!)
-------------------------
Older versions anchored PROJECT_ROOT to the physical location of this scripts
folder (using Path(__file__).resolve()). On macOS, that can unexpectedly resolve
into ~/.Trash/... if a user has:
  - multiple copies of the project, OR
  - a symlink/alias to a trashed copy.

This version prefers the *current working directory* (cwd), looking upward for
"config.yaml" + a "scripts" folder.

If you ever see output paths pointing into ~/.Trash, run:
  python scripts/00a_debug_paths.py
and make sure you're executing from the intended project folder.

Optional override:
A legacy environment variable (`MOSAIC_SCREENING_ROOT`) is still supported to force the project root.
Example:
  export MOSAIC_SCREENING_ROOT="$(pwd)"
"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml


# -----------------------------
# Paths / config
# -----------------------------


def _search_up_for_root(start: Path) -> Optional[Path]:
    """Search upward from *start* for a directory that looks like the project root."""
    start = start.resolve() if start.exists() else start
    for p in [start] + list(start.parents):
        if (p / "config.yaml").exists() and (p / "scripts").exists():
            return p
    return None


def find_project_root() -> Path:
    """Determine the pipeline project root.

    Priority:
    1) MOSAIC_SCREENING_ROOT env var (explicit override)
    2) Nearest parent of cwd with config.yaml + scripts/
    3) Nearest parent of this file (utils.py) with config.yaml + scripts/
    4) Fallback: parent of this file (non-symlink-resolving)
    """

    env_root = os.environ.get("MOSAIC_SCREENING_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()

    root = _search_up_for_root(Path.cwd())
    if root is not None:
        return root

    # Use .absolute() (not .resolve()) to avoid jumping to a symlink target in ~/.Trash
    here_root = Path(__file__).absolute().parents[1]
    root = _search_up_for_root(here_root)
    if root is not None:
        return root

    return here_root


PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DOCS_DIR = PROJECT_ROOT / "docs"

CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def ensure_dirs() -> None:
    """Ensure standard directories exist."""
    for p in [RAW_DIR, PROCESSED_DIR, OUTPUTS_DIR, DOCS_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def load_config(path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load YAML config; return empty dict if missing."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def debug_paths() -> Dict[str, str]:
    """Return key paths for troubleshooting."""
    return {
        "cwd": str(Path.cwd()),
        "project_root": str(PROJECT_ROOT),
        "config_path": str(CONFIG_PATH),
        "raw_dir": str(RAW_DIR),
        "processed_dir": str(PROCESSED_DIR),
        "outputs_dir": str(OUTPUTS_DIR),
        "docs_dir": str(DOCS_DIR),
        "mosaic_screening_root_env": os.environ.get("MOSAIC_SCREENING_ROOT", ""),
    }


# -----------------------------
# Normalization
# -----------------------------

_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_WS_RE = re.compile(r"\s+")


def clean_whitespace(s: Any) -> str:
    if s is None:
        return ""
    s = str(s)
    s = s.replace("\u00ad", "")  # soft hyphen
    s = s.replace("\ufeff", "")  # BOM
    s = _WS_RE.sub(" ", s).strip()
    # Pandas often stringifies missing values as "nan"; treat common sentinels as empty
    if s.lower() in {"nan", "none", "null"}:
        return ""
    return s


def normalize_doi(doi: Any) -> str:
    """Normalize DOI to lower-case bare form (no URL prefix)."""
    doi = clean_whitespace(doi).lower()
    doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
    doi = doi.replace("doi:", "")
    doi = doi.strip()
    # simple DOI pattern cleanup
    doi = doi.strip(" .")
    return doi


def normalize_title(title: Any) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    title = clean_whitespace(title).lower()
    title = _PUNCT_RE.sub(" ", title)
    title = _WS_RE.sub(" ", title).strip()
    return title


def parse_year(val: Any) -> Optional[int]:
    """Extract a 4-digit year if present."""
    if val is None:
        return None
    s = clean_whitespace(val)
    if not s:
        return None
    m = re.search(r"(19\d{2}|20\d{2})", s)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def hash_string(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]


def make_record_id(title: str, year: Optional[int], doi: str = "", first_author: str = "") -> str:
    """Stable-ish record id based on DOI if available, else title+year+author."""
    doi_norm = normalize_doi(doi)
    if doi_norm:
        return f"doi_{hash_string(doi_norm)}"

    key = f"{normalize_title(title)}|{year or ''}|{clean_whitespace(first_author).lower()}"
    return f"rec_{hash_string(key)}"


def coalesce(*vals: Any) -> str:
    """Return the first non-empty string from vals."""
    for v in vals:
        s = clean_whitespace(v)
        if s:
            return s
    return ""


# -----------------------------
# CSV helpers
# -----------------------------


def read_csv_flexible(path: Path) -> pd.DataFrame:
    """Read CSV/TSV with light heuristics."""
    # try common separators
    for sep in [",", "\t", ";", "|"]:
        try:
            df = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8")
            # heuristically accept if > 1 column
            if df.shape[1] > 1:
                return df
        except Exception:
            continue

    # fallback: let pandas sniff
    return pd.read_csv(path, dtype=str, encoding="utf-8", engine="python")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# -----------------------------
# Column mappings (common exports)
# -----------------------------

# A best-effort mapping for CSV exports from common tools (Zotero/Scopus/WoS/ERIC)
CSV_COLUMN_MAP: Dict[str, str] = {
    # title
    "title": "title",
    "document title": "title",
    "article title": "title",
    "primary title": "title",
    "t1": "title",

    # abstract
    "abstract": "abstract",
    "abstract note": "abstract",

    # year
    "year": "year",
    "publication year": "year",
    "py": "year",
    "y1": "year",
    "date": "year",

    # authors
    "authors": "authors",
    "author": "authors",
    "au": "authors",
    "author names": "authors",

    # doi
    "doi": "doi",

    # url
    "url": "url",
    "link": "url",

    # keywords
    "keywords": "keywords",
    "author keywords": "keywords",
    "kw": "keywords",

    # source / publication
    "source title": "publication",
    "journal": "publication",
    "publication title": "publication",
    "secondary title": "publication",
    "jo": "publication",
    "jf": "publication",

    # type
    "document type": "type",
    "ty": "type",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to a standard set using CSV_COLUMN_MAP."""
    if df.empty:
        return df

    col_map: Dict[str, str] = {}
    for c in df.columns:
        key = clean_whitespace(c).lower()
        if key in CSV_COLUMN_MAP:
            col_map[c] = CSV_COLUMN_MAP[key]

    df2 = df.rename(columns=col_map).copy()

    # ensure required columns exist
    for col in ["title", "abstract", "year", "authors", "doi", "url", "keywords", "publication", "type"]:
        if col not in df2.columns:
            df2[col] = ""

    # keep only known cols + any extras
    return df2


def split_authors(authors: str) -> List[str]:
    """Split author strings into a list (best effort)."""
    authors = clean_whitespace(authors)
    if not authors:
        return []

    # common separators: ';', ' and ', '|'
    if ";" in authors:
        parts = [p.strip() for p in authors.split(";") if p.strip()]
    elif "|" in authors:
        parts = [p.strip() for p in authors.split("|") if p.strip()]
    elif " and " in authors.lower():
        parts = [p.strip() for p in re.split(r"\s+and\s+", authors, flags=re.IGNORECASE) if p.strip()]
    else:
        # last resort: comma-separated may also be "Last, First" so avoid splitting blindly
        parts = [authors]

    return parts


def first_author(authors: str) -> str:
    parts = split_authors(authors)
    return parts[0] if parts else ""

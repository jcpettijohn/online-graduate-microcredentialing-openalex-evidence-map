"""00z_reset_project.py

Reset the workspace so reruns do not *accidentally* stack old exports.

Why this exists
--------------
The ingestion step (scripts/01_ingest_records.py) intentionally ingests *all*
export files it can find under data/raw/. This is great when you mean to merge
multiple sources (e.g., two OpenAlex runs + licensed database exports), but it
also means that old smoke tests and previous runs can inflate counts if left
in data/raw/.

This script provides an explicit, auditable "start fresh" action:
- **archive mode (default)**: moves existing files into archive/<timestamp>/...
- **purge mode**: deletes existing files

It never deletes or moves the code itself — only run artifacts.

Examples
--------
Archive everything (recommended):
    python scripts/00z_reset_project.py --archive

Purge everything (destructive):
    python scripts/00z_reset_project.py --purge

Only clear outputs (keep raw/processed):
    python scripts/00z_reset_project.py --archive --only outputs

Dry run:
    python scripts/00z_reset_project.py --archive --dry-run

After running, your directories are recreated with .gitkeep placeholders.
"""


# Reviewed for public release: 2026-01-21

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List

from utils import OUTPUTS_DIR, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, ensure_dirs


@dataclass
class Target:
    name: str
    path: Path


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _iter_files(dir_path: Path) -> Iterable[Path]:
    if not dir_path.exists():
        return []
    # Include nested files (e.g., outputs/notes/*.md)
    return [p for p in dir_path.rglob("*") if p.is_file()]


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _should_keep(p: Path) -> bool:
    # Keep gitkeep placeholders (repository hygiene)
    return p.name == ".gitkeep"


def archive_or_purge(targets: List[Target], mode: str, only: List[str], dry_run: bool) -> Path | None:
    assert mode in {"archive", "purge"}

    selected = [t for t in targets if (not only or t.name in set(only))]

    archive_root: Path | None = None
    if mode == "archive":
        archive_root = PROJECT_ROOT / "archive" / _timestamp()
        _safe_mkdir(archive_root)

    for t in selected:
        _safe_mkdir(t.path)
        files = _iter_files(t.path)
        # Filter .gitkeep
        files = [f for f in files if not _should_keep(f)]

        if not files:
            continue

        if mode == "purge":
            for f in files:
                if dry_run:
                    print(f"[dry-run] delete {f}")
                else:
                    try:
                        f.unlink()
                    except IsADirectoryError:
                        shutil.rmtree(f)
            continue

        # archive
        assert archive_root is not None
        dest_dir = archive_root / t.name
        _safe_mkdir(dest_dir)
        for f in files:
            rel = f.relative_to(t.path)
            dest = dest_dir / rel
            _safe_mkdir(dest.parent)
            if dry_run:
                print(f"[dry-run] move {f} -> {dest}")
            else:
                shutil.move(str(f), str(dest))

    # Recreate dirs + .gitkeep
    if not dry_run:
        ensure_dirs()
        for t in targets:
            _safe_mkdir(t.path)
            gitkeep = t.path / ".gitkeep"
            if not gitkeep.exists():
                gitkeep.write_text("", encoding="utf-8")

    return archive_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset (archive/purge) run artifacts so counts do not stack across reruns.")
    parser.add_argument(
        "--archive",
        action="store_true",
        help="Archive existing artifacts into archive/<timestamp>/ (recommended).",
    )
    parser.add_argument(
        "--purge",
        action="store_true",
        help="Delete existing artifacts (destructive).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["raw", "processed", "outputs"],
        default=[],
        help="Only reset selected areas (raw / processed / outputs). Default: all.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would happen without moving/deleting files.",
    )

    args = parser.parse_args()

    if args.archive and args.purge:
        raise SystemExit("Choose only one: --archive OR --purge")

    mode = "archive" if args.archive or not args.purge else "purge"

    targets = [
        Target("raw", RAW_DIR),
        Target("processed", PROCESSED_DIR),
        Target("outputs", OUTPUTS_DIR),
    ]

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Mode       : {mode}{' (dry-run)' if args.dry_run else ''}")
    print(f"Targets    : {', '.join(args.only) if args.only else 'raw, processed, outputs'}")

    archive_root = archive_or_purge(targets, mode=mode, only=args.only, dry_run=args.dry_run)

    if mode == "archive" and archive_root is not None:
        print(f"Archive written to: {archive_root}")

    if args.dry_run:
        print("Dry run complete. No files were modified.")
    else:
        print("Reset complete. Workspace is ready for a clean rerun.")


if __name__ == "__main__":
    main()

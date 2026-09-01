"""Straighten already-rendered PDF pages in place, keeping the originals.

Pages rendered out of a PDF of photographs are not level, and the error
varies down the page - see preprocess.straighten_page. Every later stage
locates a note by comparing its row against four scalar line positions, so
a page whose lines slope by one or two staff positions across the width
reads those notes at the wrong pitch, worst at the ends of a line where
most of the music is.

New renders are straightened as they are written. This fixes pages that
were rendered before that, and it is safe to re-run: pages already
straightened measure as level and are left alone.

The original of every page it changes is copied into a `_raw` folder beside
it first, so nothing is lost and the effect can be compared.

Usage:
    python scripts/straighten_pages.py "photos/AR I -25_pages"
    python scripts/straighten_pages.py <folder> --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from pipeline import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    folder = args.folder if args.folder.is_absolute() else PROJECT_ROOT / args.folder
    if not folder.is_dir():
        print(f"not a folder: {folder}")
        return 1

    pages = sorted(folder.glob("*.png"))
    if not pages:
        print(f"no pages in {folder}")
        return 1

    raw_dir = folder.parent / f"{folder.name}_raw"
    changed = skipped = 0
    print(f"{'page':>16} {'worst slope':>12}  what happened")
    print("-" * 62)
    for path in pages:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{path.name:>16} {'':>12}  unreadable, left alone")
            continue
        fixed, info = preprocess.straighten_page(gray)
        if not info.get("applied"):
            skipped += 1
            worst = info.get("worst_px")
            detail = (f"{worst:.0f}px" if worst is not None else "")
            print(f"{path.name:>16} {detail:>12}  left alone "
                  f"({info.get('reason', '')})")
            continue
        print(f"{path.name:>16} {info['worst_px']:11.0f}px  "
              f"straightened from {info['lines']} lines"
              + ("  (dry run)" if args.dry_run else ""))
        if args.dry_run:
            continue
        raw_dir.mkdir(exist_ok=True)
        backup = raw_dir / path.name
        if not backup.exists():
            shutil.copy2(path, backup)
        cv2.imwrite(str(path), fixed)
        changed += 1

    print(f"\nstraightened {changed}, left alone {skipped}")
    if changed and not args.dry_run:
        print(f"originals kept in {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Resolve a photograph's filename to the printed page number it shows.

`page_007.png` is a photo ordinal. Everything that matters keys on the *printed*
page number instead — `schema.sql` says so of `page.page_number`, and
`gregobase_page_index` is useless without it. Nothing in the project recorded
the relationship between the two, so this does.

A folder of photographs carries a `pages.json` beside the images:

    {"book": "ar1", "first_printed_page": 25, "anchors": {"page_012.png": 38}}

The first image in the folder shows `first_printed_page`, and each subsequent
image is one page on. `anchors` re-base the count from that image forward, which
is the shape the error actually takes: you photograph a book, discover at some
point that you are one out, and everything after that point is one out too.
Fixing one photo one-at-a-time would leave the rest wrong.

Getting this wrong is quiet — every GregoBase lookup for the folder simply
returns the wrong page's chants — so `resolve_folder()` reports the whole
mapping and callers are expected to show it before trusting it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SIDECAR_NAME = "pages.json"

# The formats the pipeline actually reads; kept in step with
# editor/server.py:IMAGE_SUFFIXES.
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Folders holding pre-correction copies, which are not pages in their own right.
BACKUP_SUFFIX = "_raw"

_ORDINAL_RE = re.compile(r"(\d+)(?!.*\d)")   # the last run of digits in a name


class PageMapError(Exception):
    """The sidecar is missing or does not describe this folder."""


def ordinal(filename: str) -> int | None:
    """The photo ordinal encoded in a filename, e.g. page_007.png -> 7."""
    match = _ORDINAL_RE.search(Path(filename).stem)
    return int(match.group(1)) if match else None


def images_in(folder: Path) -> list[str]:
    """Image filenames in a folder, in ordinal order, ignoring backups."""
    folder = Path(folder)
    names = [
        p.name
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(names, key=lambda n: (ordinal(n) is None, ordinal(n) or 0, n))


@dataclass
class PageMap:
    """The printed-page mapping for one folder of photographs."""

    book: str
    first_printed_page: int
    anchors: dict[str, int] = field(default_factory=dict)
    folder: Path | None = None

    def _anchor_points(self, names: list[str]) -> list[tuple[int, int]]:
        """(ordinal, printed page) pairs, ascending, with the implicit first."""
        ordinals = [o for o in (ordinal(n) for n in names) if o is not None]
        if not ordinals:
            raise PageMapError(f"no numbered images in {self.folder}")
        points = [(min(ordinals), self.first_printed_page)]
        for name, page in self.anchors.items():
            anchor_ordinal = ordinal(name)
            if anchor_ordinal is None:
                raise PageMapError(f"anchor {name!r} carries no ordinal")
            points.append((anchor_ordinal, int(page)))
        # A later anchor at the same ordinal as the implicit first wins.
        merged: dict[int, int] = {}
        for anchor_ordinal, page in points:
            merged[anchor_ordinal] = page
        return sorted(merged.items())

    def resolve(self, filename: str, names: list[str] | None = None) -> int | None:
        """The printed page a photograph shows, or None if it has no ordinal."""
        this = ordinal(filename)
        if this is None:
            return None
        if names is None:
            if self.folder is None:
                raise PageMapError("resolve() needs either a folder or a name list")
            names = images_in(self.folder)
        base_ordinal, base_page = self._anchor_points(names)[0]
        for anchor_ordinal, page in self._anchor_points(names):
            if anchor_ordinal <= this:
                base_ordinal, base_page = anchor_ordinal, page
            else:
                break
        return base_page + (this - base_ordinal)

    def as_dict(self) -> dict:
        return {
            "book": self.book,
            "first_printed_page": self.first_printed_page,
            "anchors": self.anchors,
        }


def sidecar_path(folder: Path | str) -> Path:
    return Path(folder) / SIDECAR_NAME


def load(folder: Path | str) -> PageMap | None:
    """Read a folder's pages.json, or None if it has none."""
    folder = Path(folder)
    path = sidecar_path(folder)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = {"book", "first_printed_page"} - set(data)
    if missing:
        raise PageMapError(f"{path} is missing {', '.join(sorted(missing))}")
    return PageMap(
        book=str(data["book"]),
        first_printed_page=int(data["first_printed_page"]),
        anchors={str(k): int(v) for k, v in (data.get("anchors") or {}).items()},
        folder=folder,
    )


def save(folder: Path | str, page_map: PageMap) -> Path:
    folder = Path(folder)
    path = sidecar_path(folder)
    path.write_text(
        json.dumps(page_map.as_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return path


def infer_last_page(folder: Path | str) -> int | None:
    """Guess the *last* printed page from a folder name like "AR I -25_pages".

    The number in the name is where the batch stops, not where it starts:
    "AR I -25_pages" holds 23 photographs, and the first shows printed page 3
    while the last shows printed page 25. Read as a first page it would put
    every lookup 22 pages out.

    Still only a suggestion — the folder was named by hand. Callers derive the
    first page from it and print the whole mapping for checking.
    """
    stem = Path(folder).name
    stem = stem[: -len("_pages")] if stem.endswith("_pages") else stem
    match = re.search(r"-\s*(\d+)\s*$", stem)
    return int(match.group(1)) if match else None


def first_page_from_last(folder: Path | str, last_printed_page: int) -> int:
    """The first printed page implied by a last page and a contiguous run."""
    count = len(images_in(Path(folder)))
    if not count:
        raise PageMapError(f"no images in {folder}")
    return last_printed_page - count + 1


def resolve_folder(folder: Path | str) -> list[tuple[str, int]]:
    """Every image in a folder paired with the printed page it shows.

    Raises if the folder has no sidecar — callers should offer to write one
    rather than guess, because a wrong offset is invisible downstream.
    """
    folder = Path(folder)
    page_map = load(folder)
    if page_map is None:
        raise PageMapError(
            f"{folder} has no {SIDECAR_NAME}; create one with "
            f"`progress.py map-photos {folder} --book ar1 --first-page N`"
        )
    names = images_in(folder)
    resolved = [(n, page_map.resolve(n, names)) for n in names]
    return [(n, p) for n, p in resolved if p is not None]

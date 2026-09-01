"""Stage 2 — group staff systems into chants.

A chant is a title/incipit plus one or more staff systems with their lyrics.
Deciding where one ends and the next begins is the step that determines whether
everything downstream is even looking at the right notation, so it combines
three independent signals rather than trusting any one:

  1. a decorated initial in the left margin, which begins a chant;
  2. the vertical gap above a staff, which is wider between chants than between
     the systems of one chant;
  3. the double bar (``::``) that closes a chant, detected as a pair of tall
     strokes near the end of a system.

Where they agree, confidence is high. Where they disagree, the chant is flagged
rather than silently split — a wrong boundary is more expensive than a review.

The GregoBase page index gives an expected chant count for the page. It is used
as a *check*, never as an override: a mismatch is reported as the segmentation
accuracy signal the plan calls for, but the image decides.

Output contract, per page, under ``work/chants/``:

    {book}_{page:04d}/segment.json          boundaries, signals, continuation
    {book}_{page:04d}/c{n}_s{m}.png         one crop per staff system

Usage:
    python pipeline/segment.py work/pages/ar2_0045.json
    python pipeline/segment.py work/pages/            # every preprocessed page
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import store  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_PAGES = PROJECT_ROOT / "work" / "pages"
WORK_CHANTS = PROJECT_ROOT / "work" / "chants"

# How far above and below a staff to crop, in multiples of the staff line
# spacing. Below must reach past the lyric line; above must clear the tops of
# neumes that sit over the top line.
CROP_ABOVE = 1.2
CROP_BELOW = 2.6

# A gap this many times the median inter-system gap marks a chant boundary.
GAP_BOUNDARY_RATIO = 1.45

# Ink in the left margin above this multiple of the page's median margin ink
# counts as a decorated initial.
INITIAL_INK_RATIO = 2.2


@dataclass
class SystemBox:
    """One staff system, as cropped."""

    index: int          # index within the page
    staff_index: int
    x: int
    y: int
    w: int
    h: int
    crop_path: str = ""


@dataclass
class ChantBlock:
    """One chant on this page."""

    index: int
    systems: list[SystemBox]
    starts_with_initial: bool
    ends_with_double_bar: bool
    gap_above: float
    confidence: float
    continues_onto_next_page: bool = False
    continues_from_previous_page: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class PageSegmentation:
    book: str
    page_number: int
    processed_path: str
    chants: list[ChantBlock]
    expected_chant_count: int | None
    expected_incipits: list[str]
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# ---------------------------------------------------------------------------
# Signal detection
# ---------------------------------------------------------------------------


def _ink(binary: np.ndarray) -> np.ndarray:
    """1 where there is ink, 0 where there is paper."""
    return (binary < 128).astype(np.uint8)


def text_block_bounds(binary: np.ndarray, staves: list[dict]) -> tuple[int, int]:
    """Left and right edges of the notated area.

    Taken from the staff lines themselves rather than from all page ink, so
    marginal initials and page furniture do not widen it — we need the staff
    start precisely, because "left of it" is where initials live.
    """
    ink = _ink(binary)
    width = ink.shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, width // 12), 1))
    lines_only = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)

    columns = lines_only.sum(axis=0)
    threshold = max(1.0, 0.25 * float(columns.max()))
    occupied = np.flatnonzero(columns >= threshold)
    if occupied.size == 0:
        return 0, width - 1
    return int(occupied[0]), int(occupied[-1])


def detect_initials(
    binary: np.ndarray, staves: list[dict], left: int
) -> tuple[list[bool], list[float]]:
    """Does each staff have a decorated initial to its left?

    Solesmes sets a large ornamental capital at the start of every chant,
    hanging in the margin beside the first staff. Its ink mass dwarfs whatever
    else appears there, so a simple ratio against the page's own median is both
    robust and self-calibrating — no absolute threshold to tune per book.
    """
    ink = _ink(binary)
    spacing = float(np.median([s["spacing"] for s in staves]))
    margin_w = int(3.5 * spacing)
    x0 = max(0, left - margin_w)

    masses: list[float] = []
    for staff in staves:
        y0 = int(max(0, staff["top"] - 1.5 * spacing))
        y1 = int(min(ink.shape[0], staff["bottom"] + 1.5 * spacing))
        window = ink[y0:y1, x0:left] if left > x0 else ink[y0:y1, :1]
        masses.append(float(window.sum()))

    if not masses:
        return [], []

    # Compare against the median of the *quieter* staves: on a page where most
    # staves are continuations, the median is near zero and any initial stands
    # out; where most staves start chants, it stays honest because we use the
    # lower half.
    baseline = float(np.median(sorted(masses)[: max(1, len(masses) // 2)]))
    floor = 0.06 * spacing * spacing  # ignore speckle
    flags = [m > max(baseline * INITIAL_INK_RATIO, floor) for m in masses]
    return flags, masses


def detect_double_bar(
    binary: np.ndarray, staff: dict, left: int, right: int
) -> bool:
    """Does this system end with a double bar (``::``)?

    A double bar is two full-height strokes crossing all four lines near the
    end of a system. Looking for tall vertical ink runs in the right-hand
    portion distinguishes it from a single bar (one stroke) and from neumes
    (which never span the full staff height).
    """
    ink = _ink(binary)
    spacing = float(staff["spacing"])
    y0 = int(max(0, staff["line_y"][0] - 0.2 * spacing))
    y1 = int(min(ink.shape[0], staff["line_y"][-1] + 0.2 * spacing))
    if y1 - y0 < 3:
        return False

    band = ink[y0:y1, :]
    staff_height = y1 - y0
    # A bar spans essentially the whole staff; 75% tolerates a broken scan.
    tall = band.sum(axis=0) >= 0.75 * staff_height

    # Only consider the final third of the notated width.
    search_from = int(right - 0.33 * (right - left))
    tall[:search_from] = False

    # Collapse adjacent columns into strokes.
    strokes: list[tuple[int, int]] = []
    start: int | None = None
    for x, flag in enumerate(tall):
        if flag and start is None:
            start = x
        elif not flag and start is not None:
            strokes.append((start, x))
            start = None
    if start is not None:
        strokes.append((start, len(tall)))

    if len(strokes) < 2:
        return False

    # Two strokes within about a staff-space of each other are a double bar.
    for (a0, a1), (b0, _) in zip(strokes, strokes[1:]):
        if 0 < b0 - a1 <= 1.6 * spacing:
            return True
    return False


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------


def group_into_chants(
    staves: list[dict],
    initials: list[bool],
    double_bars: list[bool],
) -> tuple[list[list[int]], list[str], list[float]]:
    """Decide which staves belong to the same chant.

    Returns (groups of staff indices, per-group notes, per-group gap above).
    """
    if not staves:
        return [], [], []

    gaps = [0.0]
    for prev, cur in zip(staves, staves[1:]):
        gaps.append(float(cur["top"] - prev["bottom"]))

    interior = [g for g in gaps[1:] if g > 0]
    median_gap = float(np.median(interior)) if interior else 0.0

    groups: list[list[int]] = [[0]]
    notes: list[str] = []
    for i in range(1, len(staves)):
        wide_gap = median_gap > 0 and gaps[i] > GAP_BOUNDARY_RATIO * median_gap
        after_close = double_bars[i - 1] if i - 1 < len(double_bars) else False
        has_initial = initials[i] if i < len(initials) else False

        # Any one signal opens a new chant; agreement raises confidence later.
        if has_initial or wide_gap or after_close:
            groups.append([i])
            if not has_initial and not after_close:
                notes.append(
                    f"staff {i}: split on gap alone ({gaps[i]:.0f}px "
                    f"vs median {median_gap:.0f}px)"
                )
        else:
            groups[-1].append(i)

    group_gaps = [gaps[g[0]] for g in groups]
    return groups, notes, group_gaps


def score_confidence(
    has_initial: bool, ends_closed: bool, gap_above: float, median_gap: float
) -> float:
    """How much to trust this boundary.

    Deliberately conservative: a chant identified by only one of the three
    signals lands low enough to sort to the front of the review queue.
    """
    score = 0.0
    if has_initial:
        score += 0.5
    if ends_closed:
        score += 0.3
    if median_gap > 0 and gap_above > GAP_BOUNDARY_RATIO * median_gap:
        score += 0.2
    return round(min(1.0, score), 3)


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------


def crop_systems(
    binary: np.ndarray,
    staves: list[dict],
    indices: Sequence[int],
    left: int,
    right: int,
    out_dir: Path,
    chant_index: int,
) -> list[SystemBox]:
    """Write one image per staff system of a chant."""
    boxes: list[SystemBox] = []
    height, width = binary.shape[:2]
    pad_x = int(0.6 * float(np.median([s["spacing"] for s in staves])))

    for n, staff_index in enumerate(indices):
        staff = staves[staff_index]
        spacing = float(staff["spacing"])
        y0 = int(max(0, staff["line_y"][0] - CROP_ABOVE * spacing))
        y1 = int(min(height, staff["line_y"][-1] + CROP_BELOW * spacing))
        # Include the margin, so a decorated initial appears in the crop the
        # model sees — it carries the first letter of the incipit.
        x0 = int(max(0, left - 4.0 * spacing))
        x1 = int(min(width, right + pad_x))

        crop = binary[y0:y1, x0:x1]
        path = out_dir / f"c{chant_index:02d}_s{n:02d}.png"
        cv2.imwrite(str(path), crop)

        boxes.append(
            SystemBox(
                index=n,
                staff_index=staff_index,
                x=x0, y=y0, w=x1 - x0, h=y1 - y0,
                crop_path=_rel(path),
            )
        )
    return boxes


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


# ---------------------------------------------------------------------------
# Page orchestration
# ---------------------------------------------------------------------------


NAME_RE = re.compile(r"^(?P<book>ar1|ar2)_(?P<page>\d{1,4})$", re.IGNORECASE)


def segment_page(geometry_json: Path, out_root: Path = WORK_CHANTS) -> PageSegmentation:
    geometry = json.loads(geometry_json.read_text(encoding="utf-8"))
    staves = geometry.get("staves", [])
    warnings: list[str] = []

    match = NAME_RE.match(geometry_json.stem)
    if not match:
        raise ValueError(
            f"cannot derive book/page from {geometry_json.name}; "
            "expected a name like ar2_0045.json"
        )
    book = match.group("book").lower()
    page_number = int(match.group("page"))

    binary_path = PROJECT_ROOT / geometry["processed_path"]
    binary = cv2.imread(str(binary_path), cv2.IMREAD_GRAYSCALE)
    if binary is None:
        raise ValueError(f"could not read preprocessed page: {binary_path}")

    out_dir = out_root / f"{book}_{page_number:04d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # What GregoBase says should be here — a check, not an instruction.
    expected_count: int | None = None
    expected_incipits: list[str] = []
    with store.session() as conn:
        rows = store.chants_on_page(conn, book, page_number)
        if rows:
            expected_count = len(rows)
            expected_incipits = [r["incipit"] or "" for r in rows]

    if not staves:
        warnings.append("no staves in geometry; nothing to segment")
        segmentation = PageSegmentation(
            book=book, page_number=page_number,
            processed_path=geometry["processed_path"],
            chants=[], expected_chant_count=expected_count,
            expected_incipits=expected_incipits, warnings=warnings,
        )
        (out_dir / "segment.json").write_text(segmentation.to_json(), encoding="utf-8")
        return segmentation

    left, right = text_block_bounds(binary, staves)
    initials, _ = detect_initials(binary, staves, left)
    double_bars = [detect_double_bar(binary, s, left, right) for s in staves]

    groups, notes, group_gaps = group_into_chants(staves, initials, double_bars)
    warnings.extend(notes)

    gaps = [float(c["top"] - p["bottom"]) for p, c in zip(staves, staves[1:])]
    median_gap = float(np.median(gaps)) if gaps else 0.0

    chants: list[ChantBlock] = []
    for i, (indices, gap_above) in enumerate(zip(groups, group_gaps)):
        has_initial = initials[indices[0]] if indices[0] < len(initials) else False
        ends_closed = double_bars[indices[-1]] if indices[-1] < len(double_bars) else False
        boxes = crop_systems(binary, staves, indices, left, right, out_dir, i)

        chants.append(
            ChantBlock(
                index=i,
                systems=boxes,
                starts_with_initial=has_initial,
                ends_with_double_bar=ends_closed,
                gap_above=round(gap_above, 1),
                confidence=score_confidence(
                    has_initial, ends_closed, gap_above, median_gap
                ),
            )
        )

    # Cross-page continuation. The last chant on a page that does not close
    # with a double bar carries on; the first chant on a page that opens
    # without an initial is a continuation. Both flags are recorded here and
    # linked across pages by `link_continuations` once neighbours exist.
    if chants:
        if not chants[-1].ends_with_double_bar:
            chants[-1].continues_onto_next_page = True
            chants[-1].notes.append("no closing double bar; may continue overleaf")
        if not chants[0].starts_with_initial:
            chants[0].continues_from_previous_page = True
            chants[0].notes.append("no opening initial; may continue from previous page")

    if expected_count is not None and len(chants) != expected_count:
        warnings.append(
            f"detected {len(chants)} chants but GregoBase lists {expected_count} "
            f"for {book} p.{page_number}"
        )

    segmentation = PageSegmentation(
        book=book,
        page_number=page_number,
        processed_path=geometry["processed_path"],
        chants=chants,
        expected_chant_count=expected_count,
        expected_incipits=expected_incipits,
        warnings=warnings,
    )
    (out_dir / "segment.json").write_text(segmentation.to_json(), encoding="utf-8")
    return segmentation


def record_segmentation(seg: PageSegmentation) -> None:
    """Write the detected chants and their systems into the database."""
    with store.session() as conn:
        page_row = conn.execute(
            """
            SELECT p.id FROM page p JOIN book b ON b.id = p.book_id
            WHERE b.slug = ? AND p.page_number = ?
            """,
            (seg.book, seg.page_number),
        ).fetchone()
        if page_row is None:
            # Preprocessing registers pages; if it was run with --no-db there is
            # nothing to attach to, and silently inventing a row would hide that.
            print(
                f"  note: {seg.book} p.{seg.page_number} is not in the database; "
                "run preprocess without --no-db first to persist segmentation"
            )
            return

        page_id = int(page_row["id"])
        for chant in seg.chants:
            chant_id = store.upsert_chant(
                conn,
                page_id=page_id,
                sequence=chant.index,
                needs_review=0 if chant.confidence >= 0.7 else 1,
            )
            for box in chant.systems:
                store.upsert_system(
                    conn,
                    chant_id=chant_id,
                    sequence=box.index,
                    crop_path=box.crop_path,
                    bbox=(box.x, box.y, box.w, box.h),
                )
            store.record_provenance(
                conn, chant_id, "segmented",
                detail={
                    "systems": len(chant.systems),
                    "starts_with_initial": chant.starts_with_initial,
                    "ends_with_double_bar": chant.ends_with_double_bar,
                    "confidence": chant.confidence,
                    "continues_onto_next_page": chant.continues_onto_next_page,
                    "continues_from_previous_page": chant.continues_from_previous_page,
                },
            )


def link_continuations(book: str) -> int:
    """Join chants that run across a page break into single records.

    Runs after all pages of a book are segmented, since it needs both sides of
    the break. A chant flagged as continuing overleaf is linked to the chant
    flagged as continuing from the previous page, so the pair is stored as one
    logical chant rather than two fragments.
    """
    linked = 0
    with store.session() as conn:
        pages = conn.execute(
            """
            SELECT p.id, p.page_number FROM page p JOIN book b ON b.id = p.book_id
            WHERE b.slug = ? ORDER BY p.page_number
            """,
            (book,),
        ).fetchall()

        for prev_page, next_page in zip(pages, pages[1:]):
            if next_page["page_number"] != prev_page["page_number"] + 1:
                continue  # not adjacent; cannot be a continuation

            last = conn.execute(
                "SELECT id FROM chant WHERE page_id = ? ORDER BY sequence DESC LIMIT 1",
                (prev_page["id"],),
            ).fetchone()
            first = conn.execute(
                "SELECT id FROM chant WHERE page_id = ? ORDER BY sequence LIMIT 1",
                (next_page["id"],),
            ).fetchone()
            if not last or not first:
                continue

            prev_flags = _last_provenance(conn, int(last["id"]), "segmented")
            next_flags = _last_provenance(conn, int(first["id"]), "segmented")
            if not prev_flags or not next_flags:
                continue

            if prev_flags.get("continues_onto_next_page") and next_flags.get(
                "continues_from_previous_page"
            ):
                store.update_chant(conn, int(first["id"]), continues_from=int(last["id"]))
                store.record_provenance(
                    conn, int(first["id"]), "linked",
                    detail={
                        "continues_from_chant": int(last["id"]),
                        "from_page": prev_page["page_number"],
                        "to_page": next_page["page_number"],
                    },
                )
                linked += 1
    return linked


def _last_provenance(conn, chant_id: int, event: str) -> dict | None:
    row = conn.execute(
        """
        SELECT detail FROM provenance
        WHERE chant_id = ? AND event = ? ORDER BY created_at DESC, id DESC LIMIT 1
        """,
        (chant_id, event),
    ).fetchone()
    if row is None or not row["detail"]:
        return None
    try:
        return json.loads(row["detail"])
    except json.JSONDecodeError:
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target", type=Path, nargs="?", default=WORK_PAGES,
        help="a geometry .json from stage 1, or a directory of them",
    )
    parser.add_argument("--out", type=Path, default=WORK_CHANTS)
    parser.add_argument("--no-db", action="store_true")
    parser.add_argument(
        "--link", action="store_true",
        help="after segmenting, link chants across page breaks",
    )
    args = parser.parse_args(argv)

    if args.target.is_file():
        targets = [args.target]
    else:
        targets = sorted(
            p for p in args.target.glob("*.json") if NAME_RE.match(p.stem)
        )
    if not targets:
        print(f"no page geometry files found under {args.target}")
        return 1

    books: set[str] = set()
    mismatches = 0
    for geometry_json in targets:
        try:
            seg = segment_page(geometry_json, args.out)
        except Exception as exc:
            print(f"{geometry_json.name}: FAILED — {exc}")
            continue

        books.add(seg.book)
        if not args.no_db:
            record_segmentation(seg)

        systems = sum(len(c.systems) for c in seg.chants)
        expected = (
            f", expected {seg.expected_chant_count}"
            if seg.expected_chant_count is not None else ""
        )
        print(
            f"{seg.book} p.{seg.page_number}: {len(seg.chants)} chants "
            f"({systems} systems){expected}"
        )
        for chant in seg.chants:
            flags = []
            if chant.starts_with_initial:
                flags.append("initial")
            if chant.ends_with_double_bar:
                flags.append("closed")
            if chant.continues_from_previous_page:
                flags.append("cont-from-prev")
            if chant.continues_onto_next_page:
                flags.append("cont-to-next")
            print(
                f"    chant {chant.index}: {len(chant.systems)} systems, "
                f"confidence {chant.confidence:.2f}"
                + (f"  [{', '.join(flags)}]" if flags else "")
            )
        for warning in seg.warnings:
            print(f"    warning: {warning}")
            if "GregoBase lists" in warning:
                mismatches += 1

    if args.link and not args.no_db:
        for book in sorted(books):
            linked = link_continuations(book)
            if linked:
                print(f"\nlinked {linked} cross-page continuation(s) in {book}")

    if mismatches:
        print(f"\n{mismatches} page(s) disagreed with the GregoBase chant count")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

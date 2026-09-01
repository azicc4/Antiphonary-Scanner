"""Read a staff as structured notation: clef, notes with shapes, and bars.

`notes.py` finds note heads and their staff positions. This module turns those
raw detections into a *reading* — the thing a transcription actually needs:

    clef        c or f, and which line it sits on (c4, c3, f3, ...)
    notes       deduplicated, shape-classified (square vs diamond), grouped
                into neume columns so stacked pairs read bottom-to-top
    divisiones  the separation bars, classified by their printed height:
                quarter (,) half (;) full (:) double (::) dotted (:?) and the
                virgula (') above the staff

Everything here is geometry against the staff lines, which is what computer
vision measures well. What it deliberately does not attempt: lyric text (see
lyrics.py) and the finer shape vocabulary (quilisma, liquescents) that needs
a reader.

Usage:
    python pipeline/staffread.py work/samples/eval/16215.png
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import accidentals  # noqa: E402
from pipeline import figures  # noqa: E402
from pipeline import notes as notes_mod  # noqa: E402
from pipeline import noteshapes  # noqa: E402
from pipeline import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"

# Clef templates, loaded once. Scale-normalised by build_clef_templates.py.
_CLEF_REF_SPACING = 32.0
_clef_cache: dict | None = None


# Opt-in: automatic epiphonus (-eg) conversion. Off because the glyph is not
# reliably separable from a regular podatus at render resolution — see the
# call site in read_staff for the measurement history.
APPLY_EPIPHONUS = False

# How near in x, as a fraction of staff spacing, two heads must be before
# they count as one vertical stack (a podatus, hence squares) rather than
# successive heads of a diagonal run (a climacus, hence diamonds). Measured
# over the labelled corpus: stacked squares sit at dx≈0.00, and the closest
# neighbour any true diamond has is dx=0.44. See read_staff.
# How far the top head of a column may sit LEFT of the bottom one before the
# column is read top-down instead of bottom-up, as a fraction of a head's
# width.
#
# The two shapes that put heads in one column are drawn differently, and
# that is what settles the order. A podatus stacks its heads at the same x
# and is sung upwards, lower note first. A clivis - and the liquescent
# cephalicus, which is a clivis with a small second head - puts its LOWER
# head to the RIGHT of the higher one, and is sung downwards. So a bottom
# head sitting right of the top head means the figure descends.
#
# Measured on the benchmark, the three columns known to come out backwards
# sit at 0.12, 0.26 and 0.27 head widths of leftward offset, and the
# ascending pairs at 0.07 or less. Clivises drawn with a full head of
# offset never reach here at all - they are already separate columns.
#
# Swept against the alignment metric, with 99.0 standing for "never
# reverse": 0.08 scored 77.8% (it reverses podatuses too), 0.12 and 0.15
# both 78.9%, 0.22 78.7%, 0.35 78.5%, and never reversing 78.0%. The
# plateau from 0.12 to 0.22 is the honest answer; 0.15 sits in the middle
# of it and had the best note reading of the three (98.8% against 98.6%).
# Held out on 40 corpus chants the change carried, 71.5% -> 72.0%.
DESCENDING_DX_RATIO = 0.15

# What to write between two glyphs that a syllable carries one after the
# other. GABC runs letters together to mean "one neume" and needs a mark to
# say a new glyph begins; `/` is a small space, `!` joins with none.
#
# The Antiphonale uses both, near enough equally - 216 `/` against 287 `!`
# across its 445 chants, over 7,237 places where notes simply run on. `/` is
# the one that matches our evidence: a glyph boundary is detected HERE
# because the heads are far enough apart to see a gap, which is what `/`
# means. `!` would be claiming the two glyphs touch, which we have not
# measured.
GLYPH_SEPARATOR = "/"

# Whether to write it at all. Kept as a switch because the separators are
# what the whole porrectus measurement turns on, and a claim that they help
# should be checkable rather than remembered - turning this off reproduces
# the behaviour from before glyph boundaries reached the output, where a
# syllable's notes ran together as one neume whatever the page drew.
EMIT_GLYPH_SEPARATORS = True

# How close two detections must be to be judged the same head seen twice.
#
# The two axes do different jobs and must not be collapsed into one radius.
# The Y test is what protects a genuine stacked pair: a podatus's two heads
# sit at one x but a whole staff position apart, which is half a spacing, so
# anything under 0.30 spacings apart vertically is the same note rather than
# a stack. The X test is only asking whether the two boxes are the same box.
#
# X was 0.55 of a head's width, tighter than the detector's own merge at
# MERGE_RATIO_X = 0.80, and the gap between the two let duplicates through:
# chant 8044 reported an `f` at x=888.5 and another at x=901.5, thirteen
# pixels apart on a 17.9-pixel head, and wrote `gffh` where the page has
# `gfh`. Duplicate heads were four of the six porrectus figures still being
# missed, because one extra note inside a neume turns a porrectus into
# something else.
#
# Fitted against scripts/evaluate_porrectus.py: 0.55 and 0.70 both scored
# 33.3% recall at 37.5% precision, 0.85 and 1.00 both 44.4% at 44.4%. The
# plateau starting at 0.85 is where it lands beside the detector's own merge
# radius, which is the answer the two stages should have agreed on all
# along. Alignment sat at 82.0% for every value - removing a duplicate gives
# a syllable back the note count it should have had, so it is free.
#
# Y is NOT free, and was measured rather than assumed. Raising it to 0.50
# won one more porrectus (7 against 6) and looked like an improvement on
# that metric alone - while alignment fell from 82.0% to 78.5%. Half a
# spacing IS one staff position, so at 0.50 the test stops distinguishing a
# doubled head from a podatus and starts eating real stacked pairs.
#
# 0.35 is where it sits now, and how it got there is worth recording. At
# 0.30 it left a whole class of duplicate through - the head over `ecce` on
# page 1 of AR I -25, found twice 34px apart on a 102px spacing, needed 0.34
# to collapse. Raising it was measured at 0.40 and REFUSED: corpus
# alignment fell 75.4% to 74.3%.
#
# What changed is not this number but the detections it sees. While the
# scale ranking in notes.py was picking the smallest template that fit -
# heads reported at 0.30 of a spacing where the printed head is 0.55 - a
# wider radius merged real podatus pairs, because the heads it was given
# were half the size of the ones on the page. With the ranking corrected,
# 0.35 costs nothing on either flat set (corpus 76.0%, benchmark 82.5%,
# both unmoved) and takes the PDF pages from 61.0% to 63.6% of matched
# syllables. Do not re-measure this without checking what
# RANK_SCALE_PENALTY is doing first.
DEDUP_DX_RATIO = 0.85
DEDUP_DY_RATIO = 0.35


# Shapes that are their own sign rather than a smaller punctum, and so may
# overrule the size measurement that calls a small head 'mini'. A liquescent
# is deliberately absent: a liquescent IS a small punctum, which is exactly
# what the size test is for.
#
# The stropha was in this set and was measured out of it. The classifier
# has only 17 stropha exemplars to work from, and letting it overrule the
# size test invented three strophae on a benchmark whose gold has none,
# giving back part of what the quilisma gained. Full-size strophae are
# unaffected either way - they never reach the size test at all. The corpus
# agrees about which of these is worth the risk: a quilisma appears in 36.8%
# of its 18,748 chants and an oriscus in 24.4%, against 5.6% for the
# stropha, and those strophae cluster - 8,867 marks in 1,049 chants.
DISTINCT_GLYPHS = frozenset({"quilisma", "oriscus"})

STACK_DX_RATIO = 0.40

# How near a note head a vertical stroke may be before it is taken to be
# that note's stem rather than a bar line, in staff spacings. Fitted by
# scripts/tune_bars.py: too wide and real bars beside a melisma vanish,
# too narrow and an initio debilis stem is read as a quarter bar - which
# is exactly what chant 4461 did.
BAR_SHIELD_RATIO = 0.75

# Filtering detections by their exemplar-match score was tried and MEASURED
# INEFFECTIVE, and is recorded so it is not retried. The two populations do
# separate on that score - real detections sit at 0.98 for their tenth
# percentile against 0.85 for the false ones' median - but every threshold
# that removes a useful number of false heads removes more real ones with
# it: at 0.86 pitch accuracy fell from 94.2% to 93.5%, at 0.74 to 93.7%, and
# below 0.60 the filter does nothing at all. The false heads it would catch
# are not the ones that actually cost accuracy.

_glyph_cache: dict | None = None


def _glyph_templates() -> dict:
    """{name: (image, meta)} for fused-glyph templates (epiphonus)."""
    global _glyph_cache
    if _glyph_cache is not None:
        return _glyph_cache
    _glyph_cache = {}
    meta_path = DATA_DIR / "glyph_templates.json"
    if meta_path.exists():
        import json as _json

        meta = _json.loads(meta_path.read_text(encoding="utf-8"))
        image = cv2.imread(str(DATA_DIR / "glyph_epiphonus.png"), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            _glyph_cache["epiphonus"] = (image, meta)
        counter = cv2.imread(str(DATA_DIR / "glyph_podatus.png"), cv2.IMREAD_GRAYSCALE)
        if counter is not None:
            _glyph_cache["podatus"] = (counter, meta)
    return _glyph_cache


def _clef_templates() -> dict:
    """{kind: (template_image, anchor_y)} — the anchor is the glyph's line."""
    global _clef_cache
    if _clef_cache is not None:
        return _clef_cache
    _clef_cache = {}
    meta_path = DATA_DIR / "clef_templates.json"
    if meta_path.exists():
        import json as _json

        meta = _json.loads(meta_path.read_text(encoding="utf-8"))
        for kind, info in meta.items():
            image = cv2.imread(str(DATA_DIR / f"clef_{kind}.png"), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                _clef_cache[kind] = (image, float(info["anchor_y"]))
    return _clef_cache


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class ReadNote:
    x: float
    y: float
    position: str          # GABC letter
    shape: str = "punctum"  # 'punctum' | 'inclinatum' | 'mini' | 'quilisma'
                            # | 'oriscus' | 'stropha' | 'cavum'
    column: int = 0         # neume-column index within the staff
    glyph: int = 0          # which drawn glyph (neume) it belongs to
    score: float = 0.0
    stem: bool = False      # descending tail on the right — a virga
    from_ribbon: bool = False  # recovered from a porrectus swoosh, not a head
    kind_score: float = 0.0    # how strongly the winning shape matched
    kind_margin: float = 0.0   # how far it beat the runner-up

    # Shapes written as a suffix after the position letter. The inclinatum
    # is absent because GABC writes it by upper-casing the letter instead.
    _SUFFIX = {"quilisma": "w", "oriscus": "o", "stropha": "s", "cavum": "r"}

    @property
    def kind(self) -> str:
        """The printed name of this note — what the click-to-identify shows."""
        if self.shape == "punctum" and self.stem:
            return "virga"
        if self.shape == "mini":
            return "liquescent"
        return self.shape

    def gabc_letter(self) -> str:
        # 'mini' carries no case/suffix here: whether it renders as initio
        # debilis (-e, before its group) or deminutus (e~, after) depends on
        # its place in the column, which only the group assembler knows.
        if self.shape == "inclinatum":
            return self.position.upper()
        suffix = self._SUFFIX.get(self.shape, "")
        if not suffix and self.stem:
            suffix = "v"
        return self.position + suffix


def gabc_tokens(column_notes: list["ReadNote"]) -> str:
    """Render one neume column's notes as GABC, minis included.

    A mini note leading a multi-note group is an initio debilis (`-eg`);
    trailing or standing alone it is a liquescent deminutus (`eg~` / `e~`).
    """
    out = []
    for i, note in enumerate(column_notes):
        letter = note.gabc_letter()
        if note.shape == "mini":
            if i == 0 and len(column_notes) > 1:
                out.append(f"-{letter}")
            else:
                out.append(f"{letter}~")
        else:
            out.append(letter)
    return "".join(out)


@dataclass
class ReadBar:
    x: float
    kind: str               # ',' | ';' | ':' | '::' | ':?' | "'"


@dataclass
class StaffReading:
    index: int
    clef: str               # e.g. 'c4'; '' when unclassified
    clef_confidence: float
    notes: list[ReadNote] = field(default_factory=list)
    bars: list[ReadBar] = field(default_factory=list)
    accidentals: list = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def elements(self) -> list:
        """Notes, bars and written accidentals in reading order.

        The notes are ALREADY in reading order - left to right, and within
        a stack bottom to top, which is how a podatus is sung. Re-sorting
        them by x destroys that: two stacked heads differ by a fraction of
        a pixel in x, so a plain x sort silently returns them top-first and
        every podatus comes out backwards. Measured, that was the single
        largest source of syllables carrying the wrong notes.

        So the marks that sit BETWEEN notes are MERGED INTO the existing
        order rather than sorted alongside it. Those are the bars and the
        accidentals - a flat is placed just before the note it alters, and
        belongs in the stream at that point so the syllable carrying that
        note carries the flat too, which is where gold puts it.

        Only accidentals trusted enough to be auto-applied appear. A
        suggestion belongs in the viewer, never in the GABC: it has already
        been excluded from taking a note, and writing it would be claiming
        it after all.
        """
        merged: list = []
        markers = sorted(
            list(self.bars)
            + [a for a in self.accidentals if accidentals.is_auto(a)],
            key=lambda m: m.x,
        )
        index = 0
        for note in self.notes:
            while index < len(markers) and markers[index].x <= note.x:
                merged.append(markers[index])
                index += 1
            merged.append(note)
        merged.extend(markers[index:])
        return merged


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def dedup_notes(
    found: list, head_width: float, spacing: float
) -> list:
    """Collapse detections that are the same head seen twice.

    Two detections whose circles overlap are one note when they sit at
    essentially the same staff position. When they sit a position or more
    apart at the same x they are a genuine stacked pair (podatus) and must
    both survive — so the test is on both axes, not just distance.

    The y test is a proxy for "same position", and on a page whose spacing
    is 100px rather than 26px it is a poor one: a head found twice can land
    31px apart and miss a 30.8px threshold by a hair. Where the two
    detections resolve to the *same GABC letter* we do not need the proxy,
    because the thing the y test protects cannot be present — the notes of
    a podatus sit on two different positions by definition. Two heads that
    really are the same letter are drawn side by side with clear air
    between them (bivirga, distropha), which the x test already keeps.
    """
    kept: list = []
    for note in sorted(found, key=lambda n: -n.score):
        duplicate = False
        for other in kept:
            dx = abs(note.x - other.x)
            dy = abs(note.y - other.y)
            same_position = bool(note.position) and note.position == other.position
            if dx < DEDUP_DX_RATIO * head_width and (
                dy < DEDUP_DY_RATIO * spacing or same_position
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(note)
    kept.sort(key=lambda n: n.x)
    return kept


# ---------------------------------------------------------------------------
# Shape classification: square vs diamond
# ---------------------------------------------------------------------------


def _run_through(row: np.ndarray, centre: int) -> int:
    """Length of the contiguous ink run passing through `centre` in a row.

    A plain count of ink pixels in the row is poisoned by any staff line
    crossing the patch — it spans the full width at that row for both shapes.
    The run *through the head's own column* measures the head and nothing else.
    """
    if centre < 0 or centre >= row.size or not row[centre]:
        return 0
    left = centre
    while left > 0 and row[left - 1]:
        left -= 1
    right = centre
    while right < row.size - 1 and row[right + 1]:
        right += 1
    return right - left + 1


def classify_shape(binary: np.ndarray, x: float, y: float, spacing: float) -> str:
    """Square (punctum) or diamond (inclinatum)?

    A square is as wide near its top and bottom as at its middle; a diamond
    tapers to points. Comparing the ink-run width at the vertical centre with
    the width partway up and down separates the two — measured as runs through
    the head's own column so that staff lines crossing the patch don't count.
    """
    half = int(round(spacing * 0.30))
    y0, x0 = int(y) - half, int(x) - half
    y1, x1 = int(y) + half, int(x) + half
    if y0 < 0 or x0 < 0 or y1 >= binary.shape[0] or x1 >= binary.shape[1]:
        return "punctum"

    patch = binary[y0:y1 + 1, x0:x1 + 1] < 128
    centre_row = patch.shape[0] // 2
    centre_col = patch.shape[1] // 2

    width_mid = _run_through(patch[centre_row], centre_col)
    if width_mid < 3:
        return "punctum"   # too thin to judge; do not invent a diamond

    # Sample at a fraction of the head's OWN height, not at a fixed offset.
    # A fixed offset falls outside a short head, reads zero ink, and fakes a
    # taper — which is how squares in a stacked podatus were being reported
    # as diamonds.
    height = _run_through(patch[:, centre_col], centre_row)
    if height < 3:
        return "punctum"
    offset = max(1, int(round(height * 0.33)))

    upper = _run_through(patch[max(0, centre_row - offset)], centre_col)
    lower = _run_through(patch[min(patch.shape[0] - 1, centre_row + offset)], centre_col)
    taper = (upper + lower) / (2.0 * width_mid)

    # Measured on the corpus: squares hold 0.75–1.0 of their width a third of
    # the way up and down; diamonds fall below ~0.55.
    return "inclinatum" if taper < 0.60 else "punctum"


# ---------------------------------------------------------------------------
# Neume columns (stacked groups)
# ---------------------------------------------------------------------------


def assign_glyphs(notes: list[ReadNote], spacing: float) -> None:
    """Stamp each note with the DRAWN GLYPH it belongs to.

    Columns and glyphs are not the same thing. A column is heads sharing one
    x - a podatus. A glyph is one neume as the scribe drew it, which may hold
    several columns, and the gap that ends one is wider going down than going
    up because a porrectus's two ribbon ends sit nearly two spacings apart.
    figures.group_notes already knows all this; it was simply never asked
    outside figure naming.

    This matters to the OUTPUT, not just to naming. GABC says "one neume" by
    writing letters with nothing between them, and says "a new glyph starts
    here" with `/` or `!`. Emitting no separator at all asserts that every
    note on a syllable is a single neume, which turns any descent-then-ascent
    into a porrectus whether the page draws one or not: chant 17637 reads
    `hg/hiHGgo` in gold and came out as one run containing a porrectus that
    is not there.
    """
    if not notes:
        return
    index = 0
    for group in figures.group_notes(notes, spacing):
        for note in group:
            note.glyph = index
        index += 1


def assign_columns(notes: list[ReadNote], head_width: float) -> None:
    """Group notes into neume columns by x-proximity.

    Notes whose x-centres nearly coincide are one vertical stack (podatus and
    relatives) and must be read bottom-to-top; separate columns read left to
    right. The threshold is tight — adjacent separate notes in a melisma sit
    a full head apart, stacked heads a fraction of that.
    """
    column = -1
    last_x = None
    for note in sorted(notes, key=lambda n: n.x):
        if last_x is None or note.x - last_x > 0.62 * head_width:
            column += 1
        note.column = column
        last_x = note.x

    # Reading order: columns left to right; within a column, bottom to top,
    # which is how a podatus is sung - except where the column descends.
    # See DESCENDING_DX_RATIO: a figure whose lower head is drawn to the
    # right of its higher one is a clivis, and a clivis is sung top first.
    ordered: list[ReadNote] = []
    for index in sorted({n.column for n in notes}):
        group = sorted((n for n in notes if n.column == index),
                       key=lambda n: -n.y)
        if len(group) > 1:
            offset = (group[-1].x - group[0].x) / head_width
            if offset < -DESCENDING_DX_RATIO:
                group.reverse()
        ordered.extend(group)
    notes[:] = ordered


# ---------------------------------------------------------------------------
# Clef
# ---------------------------------------------------------------------------


def read_clef(
    binary: np.ndarray, staff, staff_left: float
) -> tuple[str, float, tuple[float, float], list[str]]:
    """Identify the clef at the head of a staff.

    Returns (clef, confidence, (x_min, x_max) of the glyph, warnings). The
    x-extent matters beyond the clef itself: the C clef's two bars are
    note-head-sized, so the note detector reports them as notes unless the
    caller excludes everything inside the clef's span.

    Method: template correlation against glyphs extracted from gold-labelled
    samples (scripts/build_clef_templates.py). Everything else was tried and
    failed against measurement — the C and F clefs here share height, width
    and taper, so geometric discriminators flip-flop; and component analysis
    breaks whenever a decorated initial fuses with or overlaps the clef.
    The line number is the staff line nearest the matched glyph's anchor;
    lines are numbered 1–4 from the bottom.
    """
    warnings: list[str] = []
    spacing = float(staff.spacing)
    top = int(max(0, staff.line_y[0] - 1.5 * spacing))
    bottom = int(min(binary.shape[0], staff.line_y[3] + 1.5 * spacing))
    x0 = int(max(0, staff_left - 0.5 * spacing))
    x1 = int(min(binary.shape[1], staff_left + 2.6 * spacing))

    region = (binary[top:bottom, x0:x1] < 128).astype(np.uint8)
    if region.sum() == 0:
        return "", 0.0, (staff_left, staff_left), ["no ink where the clef should be"]

    # Strip the staff lines from the region so bar components separate.
    line_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(10, int((x1 - x0) * 0.9)), 1)
    )
    lines = cv2.morphologyEx(region, cv2.MORPH_OPEN, line_kernel)
    glyph = cv2.subtract(region, lines)

    # Template correlation, not geometry. The C and F clefs here are both
    # ~1.7 spaces tall with near-identical tapered profiles — every
    # geometric discriminator tried against the corpus flip-flopped. They
    # are rendered glyphs, identical wherever they appear, which is the one
    # situation where template matching is simply correct. Templates are
    # extracted from gold-labelled samples by scripts/build_clef_templates.py.
    templates = _clef_templates()
    if not templates:
        return "", 0.0, (staff_left, staff_left), [
            "no clef templates; run scripts/build_clef_templates.py"
        ]

    scale = _CLEF_REF_SPACING / spacing
    search = cv2.resize(
        (glyph * 255).astype(np.uint8), None,
        fx=scale, fy=scale, interpolation=cv2.INTER_AREA,
    )

    # Pad vertically by one template height. On the first staff of a page
    # the clef often sits within half a template of the image's top edge; an
    # unpadded search cannot place the template over the true position at
    # all, so the best *reachable* match is unrelated ink lower down.
    pad = max(t.shape[0] for t, _ in templates.values())
    search = cv2.copyMakeBorder(search, pad, pad, 0, 0,
                                cv2.BORDER_CONSTANT, value=0)

    best_kind, best_score, best_centre = "", -1.0, 0.0
    for kind, (template, anchor_y) in templates.items():
        if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
            continue
        response = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(response)
        if score > best_score:
            best_kind = kind
            best_score = float(score)
            best_centre = (location[1] - pad + anchor_y) / scale + top

    if not best_kind or best_score < 0.35:
        return "", 0.0, (staff_left, staff_left), [
            f"clef match too weak (best {best_score:.2f})"
        ]

    kind = best_kind
    kind_confidence = best_score
    centre_y = best_centre
    extent = (staff_left - 2.0, staff_left + 1.25 * spacing + 2.0)
    distances = [abs(centre_y - line) for line in staff.line_y]
    nearest = int(np.argmin(distances))            # 0 = top line
    line_number = 4 - nearest
    line_confidence = 1.0 - min(1.0, distances[nearest] / (0.5 * spacing)) * 0.5

    clef = f"{kind}{line_number}"
    return clef, round(min(line_confidence, kind_confidence), 2), extent, warnings


# ---------------------------------------------------------------------------
# Divisiones
# ---------------------------------------------------------------------------


# How far above and below a line's nominal row staff_extent still looks for
# it, as a fraction of the staff spacing. 0.08 is one twelfth of a staff
# position - enough for the residual curve of a photographed page, far too
# little to reach the next line.
LINE_ROW_PAD_RATIO = 0.08


# How far along a line staff_extent walks per step, in staff spacings, and
# how much of that step must be ink for the line to be judged still there.
LINE_WALK_STEP = 0.5
LINE_WALK_FILL = 0.55


def _follow_line(ink: np.ndarray, staff, edge: float, spacing, step: int) -> float:
    """Walk one staff edge outward along the lines, letting them curve.

    `step` is -1 to walk left, +1 to walk right. Returns the column the
    walk reached, or `edge` unchanged when it cannot move.
    """
    height, width = ink.shape
    gap = float(staff.spacing)
    pad = max(2, int(round(LINE_ROW_PAD_RATIO * gap)))
    block = max(8, int(round(LINE_WALK_STEP * gap)))
    reached = float(edge)
    # Each of the four lines is followed on its own and the furthest wins,
    # because a line may genuinely be shorter than its neighbours.
    for line_y in staff.line_y:
        y = float(line_y)
        x = float(edge)
        while True:
            a = int(x - block) if step < 0 else int(x)
            b = a + block
            if a < 0 or b > width:
                break
            y0 = max(0, int(y) - pad)
            y1 = min(height, int(y) + pad + 1)
            patch = ink[y0:y1, a:b]
            if patch.size == 0:
                break
            rows = patch.sum(axis=1).astype(float)
            best = int(np.argmax(rows))
            if rows[best] < LINE_WALK_FILL * block:
                break
            y = y0 + best            # re-centre on the ink, following the bow
            x = a if step < 0 else b
            reached = min(reached, x) if step < 0 else max(reached, x)
    return reached


def staff_extent(binary: np.ndarray, staff) -> tuple[float, float]:
    """Where the staff's lines actually start and end, horizontally.

    Measured at the four line rows individually, then combined by median.
    Measuring over the whole staff band instead fails on pages with a
    decorated initial: the initial's wide serifs survive horizontal opening
    and drag the measured start of the staff into the margin — which then
    corrupts the clef window, the note left-limit and the bar search alike.
    A serif can coincide with one line row; it cannot coincide with most of
    them, so the median holds.

    The row window scales with the staff, because a fixed one is a scale
    assumption. `line_y` is a single number for a line that is not exactly
    horizontal: straightening removes the slope but not the gentle curve a
    book takes near its gutter, so towards the ends of a wide staff the
    line drifts out of a 2px window and the measurement stops early. On the
    AR pages, one staff of page 1 read its left edge at 548 with the lines
    starting near 274 - which put the clef window on the first neume,
    turning four real notes into clef. At the sample sets' 26px spacing the
    window stays 2px and nothing changes.
    """
    ink = (binary < 128).astype(np.uint8)
    width = binary.shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, width // 25), 1))
    pad = max(2, int(round(LINE_ROW_PAD_RATIO * float(staff.spacing))))

    firsts: list[float] = []
    lasts: list[float] = []
    for line_y in staff.line_y:
        y0 = max(0, int(line_y) - pad)
        y1 = min(binary.shape[0], int(line_y) + pad + 1)
        row_band = cv2.morphologyEx(ink[y0:y1, :], cv2.MORPH_OPEN, kernel)
        columns = np.flatnonzero(row_band.sum(axis=0) > 0)
        if columns.size:
            firsts.append(float(columns[0]))
            lasts.append(float(columns[-1]))

    if not firsts:
        return 0.0, float(width)

    left = float(np.median(firsts))
    right = float(np.median(lasts))

    # Then follow the lines out to their real ends. The measurement above
    # holds each line at one row, and these lines are not straight: a
    # photographed page keeps a gentle bow after straightening, so near the
    # ends the line drifts out of its row window and the scan stops early.
    # On page 1 of AR I -25 that put staff 4's left edge at 772 with the
    # ruled lines starting at 286, and the clef window then swallowed the
    # first two notes of the line - the syllables `pat:` and `procul` came
    # out with empty parentheses while `fugentur` took their notes.
    #
    # Walking outward from a column the line certainly occupies, one block
    # at a time and re-centring on the ink each time, follows the bow. It
    # can only move an edge outward, which is the safe direction: a note
    # wrongly outside the staff is read, a note wrongly inside the clef
    # window is deleted. And it cannot run away onto a decorated initial,
    # because the walk stops at the first block with no line-like ink and
    # an initial is detached from the line it sits beside.
    left = min(left, _follow_line(ink, staff, left, spacing=None, step=-1))
    right = max(right, _follow_line(ink, staff, right, spacing=None, step=1))
    return left, right


def _ink_bands(inked: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """Contiguous inked row-runs, tolerating gaps up to `max_gap` rows."""
    bands: list[tuple[int, int]] = []
    start = None
    gap = 0
    for i, flag in enumerate(inked):
        if flag:
            if start is None:
                start = i
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                bands.append((start, i - gap))
                start, gap = None, 0
    if start is not None:
        bands.append((start, len(inked) - 1 - gap))
    return bands


def read_bars(
    binary: np.ndarray, staff, staff_left: float, staff_right: float,
    note_xs: Sequence[float], clef_x_max: float = 0.0,
    shield_ratio: float = None,
) -> list[ReadBar]:
    """Find and classify the separation bars on one staff.

    A bar is a thin vertical stroke. Its *kind* is its printed height:

        ','   quarter bar — crosses only the top line's neighbourhood
        ';'   half bar    — upper half of the staff
        ':'   full bar    — all four lines
        '::'  double bar  — two full strokes close together
        ':?'  dotted bar  — full height but broken into segments
        "'"   virgula     — a small mark above the staff, touching no line
    """
    spacing = float(staff.spacing)
    top_line, bottom_line = staff.line_y[0], staff.line_y[3]

    # The virgula sits just above the top line, so the band reaches a little
    # past it — but no further: the previous staff's lyric line hangs above,
    # and letter ascenders (l, b, d, í) are vertical strokes half a space
    # tall. A band that reaches them reads text as breath marks.
    band_top = int(max(0, top_line - 1.0 * spacing))
    band_bottom = int(min(binary.shape[0], bottom_line + 0.6 * spacing))
    band = (binary[band_top:band_bottom, :] < 128).astype(np.uint8)

    # Vertical strokes: erase everything not tall and thin.
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(3, int(spacing * 0.6)))
    )
    strokes = cv2.morphologyEx(band, cv2.MORPH_OPEN, vertical_kernel)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(strokes, 8)

    candidates: list[dict] = []
    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]
        cx = float(centroids[label][0])
        # Past the clef, inside the staff, and clear of the clef's own bars.
        left_limit = max(staff_left + 1.5 * spacing, clef_x_max + 0.4 * spacing)
        if cx < left_limit or cx > staff_right + 0.5 * spacing:
            continue
        if w > 0.45 * spacing:      # too wide to be a bar
            continue
        if h < 0.5 * spacing:       # too short to be anything
            continue

        # A stroke through a note stack is part of a neume, not a bar; reject
        # anything whose x is close to a detected note head. `note_xs` must
        # include the custos, whose stem otherwise classifies as a bar.
        shield = BAR_SHIELD_RATIO if shield_ratio is None else shield_ratio
        if any(abs(cx - nx) < shield * spacing for nx in note_xs):
            continue

        stroke_top = y + band_top
        stroke_bottom = y + h + band_top
        candidates.append({
            "x": cx, "top": stroke_top, "bottom": stroke_bottom, "h": h,
            "label": label,
        })

    # Classify by the stroke's span in staff units (0 = top line, 3 = bottom
    # line). The windows are measured off this corpus, not assumed:
    #
    #     ','  quarter bar   -0.43 .. +0.60   (centred on the top line)
    #     ';'  half bar      +0.52 .. +2.70   (hangs between the outer lines)
    #     ':'  full bar       0.00 .. +3.07
    #     "'"  virgula        wholly above the staff
    bars: list[ReadBar] = []
    for cand in sorted(candidates, key=lambda c: c["x"]):
        u_top = (cand["top"] - top_line) / spacing
        u_bottom = (cand["bottom"] - top_line) / spacing
        height_u = u_bottom - u_top

        if u_bottom < -0.15:
            # Above the staff entirely. Ligature stems of high notes also live
            # here; a virgula stands alone, so demand a wider clearance from
            # any note than the ordinary shield gives.
            if 0.3 <= height_u <= 0.95 and not any(
                abs(cand["x"] - nx) < 1.3 * spacing for nx in note_xs
            ):
                bars.append(ReadBar(x=cand["x"], kind="'"))
            continue
        if u_top <= 0.25 and u_bottom >= 2.75:
            kind = ":"
        elif 0.25 <= u_top <= 0.85 and 2.25 <= u_bottom <= 2.95:
            kind = ";"
        elif -0.75 <= u_top <= -0.15 and 0.25 <= u_bottom <= 0.95:
            kind = ","
        else:
            continue            # a stem or fragment, not a bar
        bars.append(ReadBar(x=cand["x"], kind=kind))

    # The same physical bar can split into two aligned components (a dashed
    # print, a scan dropout); collapse near-coincident detections, keeping
    # the taller reading.
    # Radius chosen against the double bar: its two strokes sit ~0.44 spacing
    # apart and must both survive to be merged into '::' below; genuine
    # duplicate detections of one stroke land well inside 0.25.
    rank = {"'": 0, ",": 1, ";": 2, ":": 3, "::": 4, ":?": 3}
    deduped: list[ReadBar] = []
    for bar in bars:
        if deduped and abs(bar.x - deduped[-1].x) < 0.25 * spacing:
            if rank.get(bar.kind, 0) > rank.get(deduped[-1].kind, 0):
                deduped[-1] = bar
            continue
        deduped.append(bar)
    bars = deduped

    # Merge adjacent full bars into a double bar, and detect the dotted bar:
    # several short aligned segments in one column.
    bars = _merge_double_bars(bars, spacing)
    dotted = _dotted_bars(candidates, staff, spacing)
    for bar in dotted:
        # A dotted bar's segments may also have classified individually;
        # drop any single-stroke bars in the same column first.
        bars = [b for b in bars if abs(b.x - bar.x) > 0.8 * spacing]
        bars.append(bar)

    bars.sort(key=lambda b: b.x)
    return bars


def _merge_double_bars(bars: list[ReadBar], spacing: float) -> list[ReadBar]:
    merged: list[ReadBar] = []
    skip = False
    for i, bar in enumerate(bars):
        if skip:
            skip = False
            continue
        nxt = bars[i + 1] if i + 1 < len(bars) else None
        if (
            nxt is not None
            and bar.kind == ":" and nxt.kind == ":"
            and 0 < nxt.x - bar.x <= 1.6 * spacing
        ):
            merged.append(ReadBar(x=(bar.x + nxt.x) / 2, kind="::"))
            skip = True
        else:
            merged.append(bar)
    return merged


def _dotted_bars(candidates: list[dict], staff, spacing: float) -> list[ReadBar]:
    """Several short vertical segments stacked in one column = dotted bar."""
    by_column: dict[int, list[dict]] = {}
    for cand in candidates:
        key = int(cand["x"] / (0.6 * spacing))
        by_column.setdefault(key, []).append(cand)

    bars: list[ReadBar] = []
    for group in by_column.values():
        if len(group) < 3:
            continue
        xs = [g["x"] for g in group]
        if max(xs) - min(xs) > 0.4 * spacing:
            continue
        top = min(g["top"] for g in group)
        bottom = max(g["bottom"] for g in group)
        if (
            top <= staff.line_y[0] + 0.6 * spacing
            and bottom >= staff.line_y[3] - 0.6 * spacing
        ):
            bars.append(ReadBar(x=float(np.mean(xs)), kind=":?"))
    return bars


# ---------------------------------------------------------------------------
# Whole-staff and whole-page reading
# ---------------------------------------------------------------------------


def _head_size_at(
    binary: np.ndarray, x: float, y: float, spacing: float
) -> tuple[float, float]:
    """Ink-run width and height through a head's centre.

    Both axes matter for the full/mini distinction: in this typeface the
    liquescent head keeps most of its width but loses a third of its height,
    so a width-only test misses it.
    """
    half = int(round(spacing * 0.45))
    y0, x0 = int(y) - half, int(x) - half
    y1, x1 = int(y) + half, int(x) + half
    if y0 < 0 or x0 < 0 or y1 >= binary.shape[0] or x1 >= binary.shape[1]:
        return 0.0, 0.0
    patch = binary[y0:y1 + 1, x0:x1 + 1] < 128
    centre_row = patch.shape[0] // 2
    centre_col = patch.shape[1] // 2
    width = float(_run_through(patch[centre_row], centre_col))
    height = float(_run_through(patch[:, centre_col], centre_row))
    return width, height


def _detect_minis(
    binary: np.ndarray, staff, existing: list[ReadNote],
    clef_extent: tuple[float, float] | None,
    staff_left: float, staff_right: float,
) -> list[ReadNote]:
    """Find the small heads the full-size template pass cannot see."""
    spacing = float(staff.spacing)
    height = binary.shape[0]

    # Tighter than the main band: letter ascenders from the previous staff's
    # lyric line reach ~0.9 spaces above the top line, and at mini size they
    # match the template all too well.
    top = int(max(0, staff.line_y[0] - 0.9 * spacing))
    bottom = int(min(height, staff.line_y[3] + 1.1 * spacing))
    band = (binary[top:bottom, :] < 128).astype(np.uint8)

    # Same line-removal as the main pass.
    line_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(12, int(spacing * 1.8)), 1)
    )
    without_lines = cv2.subtract(band, cv2.morphologyEx(band, cv2.MORPH_OPEN, line_kernel))
    # The same heal as the main pass, and for the same reason - see
    # notes.HEAL_RATIO. At 0.28 this closed a head in a space onto the lines
    # either side.
    heal = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(3, int(spacing * notes_mod.HEAL_RATIO))))
    without_lines = cv2.morphologyEx(without_lines, cv2.MORPH_CLOSE, heal)

    # Blank out every already-found head so a full head's core cannot also
    # score as a mini.
    full_w = spacing * notes_mod.HEAD_WIDTH_RATIO
    full_h = spacing * notes_mod.HEAD_HEIGHT_RATIO
    for note in existing:
        x0 = int(note.x - 0.65 * full_w)
        x1 = int(note.x + 0.65 * full_w)
        y0 = int(note.y - top - 0.65 * full_h)
        y1 = int(note.y - top + 0.65 * full_h)
        without_lines[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0

    tw = max(3, int(round(full_w * 0.62)))
    th = max(3, int(round(full_h * 0.62)))
    template = np.ones((th, tw), np.float32)
    response = cv2.matchTemplate(
        without_lines.astype(np.float32), template, cv2.TM_CCORR_NORMED
    )
    peaks = notes_mod._nms(
        response, threshold=0.90,
        min_dx=max(2, int(tw * 0.7)), min_dy=max(2, int(th * 0.7)),
    )

    minis: list[ReadNote] = []
    for px, py, score in peaks:
        cx = px + tw / 2.0
        cy = py + th / 2.0 + top
        if clef_extent and clef_extent[0] <= cx <= clef_extent[1]:
            continue
        if cx < staff_left + 1.2 * spacing or cx > staff_right - 1.1 * spacing:
            continue
        # A mini must sit tight against real notation, both horizontally and
        # vertically — it is part of a neume. Letter ascenders from the staff
        # above and stray specks fail the vertical test even when a note
        # happens to sit somewhere in their column.
        if not any(
            abs(cx - n.x) < 0.85 * spacing and abs(cy - n.y) < 1.3 * spacing
            for n in existing
        ):
            continue
        position, offset = notes_mod._position_for(cy, staff.line_y, spacing)
        minis.append(
            ReadNote(x=round(cx, 1), y=round(cy, 1), position=position,
                     shape="mini", score=round(float(score), 3))
        )
    return minis


def _apply_epiphonus(binary: np.ndarray, staff, notes: list[ReadNote]) -> None:
    """Recognise the epiphonus (`-eg`) among stacked pairs.

    Templates cannot do this one — measured, the epiphonus and a regular
    podatus template both score ~1.0 on each other's sites. What separates
    them, verified on every labelled site in the corpus, is the centre-run
    width of the UPPER head: the epiphonus stacks its narrow upper head
    dead-centre (~0.94 of a head width), while a regular podatus offsets its
    heads so the run through the pair's centre column doubles (~1.7). Both
    heads also measure short (~0.77 of full height).

    A confirmed epiphonus additionally has its upper pitch corrected one
    position up: the fused glyph drags the detected centroid low, so `-eg`
    reads as e+f until fixed.
    """
    spacing = float(staff.spacing)
    head_width = spacing * notes_mod.HEAD_WIDTH_RATIO
    full_height = spacing * notes_mod.HEAD_HEIGHT_RATIO

    ordered = sorted(notes, key=lambda n: n.x)
    for a, b in zip(ordered, ordered[1:]):
        if abs(a.x - b.x) > 0.45 * spacing:
            continue
        lower, upper = (a, b) if a.y > b.y else (b, a)
        if lower.shape != "punctum" or upper.shape != "punctum":
            continue

        lw, lh = _head_size_at(binary, lower.x, lower.y, spacing)
        uw, uh = _head_size_at(binary, upper.x, upper.y, spacing)
        if lh > 0.82 * full_height or uh > 0.82 * full_height:
            continue
        if not (0 < uw <= 1.1 * head_width):
            continue
        if not (0.8 * head_width <= lw <= 1.25 * head_width):
            continue

        lower.shape = "mini"
        # The fused glyph pulls the upper centroid a position low; the true
        # interval is a third.
        index = notes_mod.LADDER.index(lower.position) + 2
        upper.position = notes_mod.LADDER[min(len(notes_mod.LADDER) - 1, index)]


def read_staff(binary: np.ndarray, staff, staff_index: int) -> StaffReading:
    spacing = float(staff.spacing)
    head_width = spacing * notes_mod.HEAD_WIDTH_RATIO

    # Keep the custos in the first pass: it is not a note, but its stem is a
    # vertical stroke, and the bar reader needs its x to avoid classifying
    # that stem as a quarter bar.
    # Staff extent first, because the note detector needs it too: it marks
    # where the music can begin, and measuring it twice by different means
    # let the two stages disagree by hundreds of pixels on a bowed staff.
    # Measured per line row (see staff_extent) so a decorated initial cannot
    # fake the start.
    staff_left, staff_right = staff_extent(binary, staff)

    raw_with_custos = notes_mod.detect_notes_on_staff(
        binary, staff, staff_index, drop_custos=False,
        bounds=(staff_left, staff_right),
    )
    shield_xs = [n.x for n in raw_with_custos]

    reading = StaffReading(index=staff_index, clef="", clef_confidence=0.0)

    # Now drop the custos from the *reading* (same rule notes.py applies):
    # it previews the next line's first note and is not sung.
    raw = list(raw_with_custos)
    while raw and raw[-1].x > staff_right - 1.1 * spacing:
        raw.pop()
    deduped = dedup_notes(raw, head_width, spacing)

    clef, clef_confidence, clef_extent, clef_warnings = read_clef(
        binary, staff, staff_left
    )
    reading.clef = clef
    reading.clef_confidence = clef_confidence
    reading.warnings.extend(clef_warnings)

    # The kind classifier works on ink with the staff lines removed, so the
    # same glyph correlates the same way whatever pitch it sits at. Built
    # once per staff — the morphology is the expensive part, not the match.
    band = noteshapes.strip_lines(binary) if noteshapes.available() else None

    for det in deduped:
        # The C clef's bars are head-sized and the detector duly reports them
        # as notes; anything inside the clef's own span is the clef.
        if clef and clef_extent[0] <= det.x <= clef_extent[1]:
            continue
        shape = classify_shape(binary, det.x, det.y, spacing)
        # Mini notes (liquescents, initio debilis) are often close enough to
        # full size for the main template to catch them anyway — what marks
        # them is size: notably narrower OR notably shorter than a full head.
        if shape == "punctum":
            width, height = _head_size_at(binary, det.x, det.y, spacing)
            full_height = spacing * notes_mod.HEAD_HEIGHT_RATIO
            if (0 < width <= 0.72 * head_width) or (
                0 < height <= 0.72 * full_height
            ):
                shape = "mini"

        # A hollow head is a punctum cavum, and the detector already knows:
        # it was found by the hole it encloses, not by matching ink. The
        # exemplar classifier must not overrule that - it has too few cavum
        # examples to shipas its own kind, so it would call every one a
        # punctum.
        if getattr(det, "hollow", False):
            shape = "cavum"

        note = ReadNote(
            x=det.x, y=det.y, position=det.position,
            shape=shape, score=det.score,
        )

        # The exemplar classifier reads the kinds geometry cannot: quilisma,
        # oriscus, stropha, and the stem that makes a square a virga. It only
        # overrides the geometric shape when it is confident.
        #
        # It does override 'mini', but only for a glyph that is genuinely a
        # different sign rather than a smaller one. The mini test is a size
        # measurement - narrower or shorter than a full head - and it is the
        # right answer for a liquescent or an initio debilis, which ARE small
        # puncta. A quilisma is not: it is a distinct toothed glyph that
        # happens to be small, and the size test was swallowing it. Measured
        # on the benchmark the classifier proposed exactly the 7 quilismas
        # gold has, every one of them clearing the confidence margin by five
        # times over, and 6 of the 7 were discarded here for being 'mini' -
        # so the transcription wrote one. Where the classifier answers
        # punctum or liquescent the size measurement still wins, because
        # there the question really is one of size.
        if band is not None:
            kind = noteshapes.classify(band, det.x, det.y, spacing)
            if kind is not None:
                note.kind_score = kind.shape_score
                note.kind_margin = kind.shape_margin
                note.stem = kind.stem
                if kind.confident and shape != "cavum":
                    if shape != "mini":
                        note.shape = (kind.shape if kind.shape != "liquescent"
                                      else shape)
                    elif kind.shape in DISTINCT_GLYPHS:
                        note.shape = kind.shape

        reading.notes.append(note)

    # Second pass for mini notes: the liquescent and initio-debilis heads are
    # ~2/3 the size of a full head, so the main template scores them below
    # threshold and they vanish — which loses exactly the notes the notation
    # marks as special. Re-search with a smaller template, keeping only hits
    # clear of already-found heads and of the clef.
    reading.notes.extend(
        _detect_minis(binary, staff, reading.notes, clef_extent if clef else None,
                      staff_left, staff_right)
    )

    # --- Shape sanity, from how the notation is actually drawn -------------
    #
    # A diamond (punctum inclinatum) belongs to a descending diagonal run —
    # the climacus. It is never a member of a vertical stack: a stack of two
    # heads at one x is a podatus, and a podatus is built from squares. So a
    # note truly stacked under another is a square, whatever the pixels
    # suggested. This is the single biggest source of shape error, because
    # the two heads of a stack sit close enough to distort each other's
    # measured taper — and they misclassify in PAIRS, which then survive the
    # lone-diamond guard below by vouching for each other.
    #
    # The cut is measured, not assumed. Over the labelled corpus, the nearest
    # neighbour of a true stacked square sits at dx≈0.00 spacing (a shared
    # stem), while no true diamond has any neighbour nearer than dx=0.44 —
    # a climacus descends diagonally, so its heads are always offset. 0.40
    # therefore rescues every stacked square without demoting one diamond;
    # the old 0.45 reached into the diamond population and cost four of them.
    for note in reading.notes:
        if note.shape != "inclinatum":
            continue
        if any(
            other is not note and abs(other.x - note.x) < STACK_DX_RATIO * spacing
            for other in reading.notes
        ):
            note.shape = "punctum"

    # A lone diamond among squares is likewise almost always a misread
    # square: inclinata come in runs. Demand a diamond neighbour, and demand
    # that the pair actually descends, as a climacus does.
    diamonds = [n for n in reading.notes if n.shape == "inclinatum"]
    for note in diamonds:
        has_kin = any(
            other is not note and other.shape == "inclinatum"
            and abs(other.x - note.x) < 2.2 * head_width
            for other in diamonds
        )
        if not has_kin:
            note.shape = "punctum"

    # Fused liquescent glyphs (the epiphonus, `-eg`) are NOT auto-converted.
    # Verdict after exhaustive measurement: at this resolution the epiphonus
    # and a regular podatus of a second are indistinguishable to every
    # discriminator tried — template correlation (both score ~1.0 on each
    # other), two-class template competition (within 0.02), ink-span (the
    # fused glyph is not continuous after line removal), and head metrics
    # (the squat 0.77-height/0.94-width signature appears at regular-podatus
    # sites too, e.g. Na(ef) in chant 15755). Auto-converting corrupted real
    # podatus pitches, which is worse than leaving the liquescent unmarked.
    # _apply_epiphonus stays available for a caller with stronger evidence
    # (the vision pass, which sees the glyph's actual curvature).
    if APPLY_EPIPHONUS:
        _apply_epiphonus(binary, staff, reading.notes)

    # --- accidentals, and the notes they were mistaken for ----------------
    # A flat is not sung, but the head detector claims its glyph as a note,
    # so an undetected accidental costs twice: the sign is lost AND a
    # phantom note takes its place. Read the signs first, then drop the
    # heads they account for.
    if band is not None and accidentals.available():
        reading.accidentals = accidentals.find_on_staff(
            band, staff, staff_left, staff_right,
            exclude_xs=[clef_extent[0], clef_extent[1]] if clef else None,
        )
        reading.accidentals = accidentals.keep_in_context(
            reading.accidentals, reading.notes, spacing, clef=reading.clef
        )
        # ONLY auto-applied kinds may take a note. A suggestion is shown to
        # the reader and nothing more.
        trusted = [a for a in reading.accidentals if accidentals.is_auto(a)]
        claimed = accidentals.claimed_note_xs(trusted, reading.notes, spacing)
        if claimed:
            reading.notes = [n for n in reading.notes if id(n) not in claimed]

    # --- the porrectus's first note, which has no head of its own ---------
    # Recovered from the ribbon itself. See figures.recover_ribbon_notes for
    # why this is safe to insert and why it fires rarely.
    if band is not None:
        ink = band > 0
        for tip_x, tip_y, position in figures.recover_ribbon_notes(
            reading.notes, spacing, staff.line_y, ink
        ):
            reading.notes.append(
                ReadNote(x=tip_x, y=tip_y, position=position,
                         shape="punctum", score=0.0, from_ribbon=True)
            )
        reading.notes.sort(key=lambda n: (n.x, -n.y))

    assign_columns(reading.notes, head_width)
    assign_glyphs(reading.notes, float(staff.spacing))

    # Shield the bar reader from EVERY note found, not just the first pass.
    # Mini notes are found in a later pass, so a shield built earlier does
    # not know about them - and an initio debilis is precisely a small head
    # hanging off a vertical stem, which is what a quarter bar looks like.
    # In chant 4461 the opening `O(-eh!/hog)` was read as a `;` for exactly
    # this reason. The custos stays in the shield too: it is not a note, but
    # its stem is a vertical stroke the bar reader would otherwise claim.
    shield_xs = list(shield_xs) + [n.x for n in reading.notes]

    reading.bars = read_bars(
        binary, staff, staff_left, staff_right, shield_xs,
        clef_x_max=clef_extent[1] if clef else 0.0,
    )
    return reading


def read_page(
    image_path: Path,
    exclude_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> tuple[list[StaffReading], list[str]]:
    """Read every staff. `exclude_boxes` are (x, y, w, h) regions whose
    detections are discarded — the psalm reference printed above a staff
    ('Ps 141,6') is text, and its digits make plausible-looking note heads.
    OCR word boxes above the staff are exactly those regions."""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"unreadable image: {image_path}")
    binary = preprocess.sauvola_threshold(gray)
    staves, warnings = preprocess.detect_staves(binary)
    readings = [read_staff(binary, staff, i) for i, staff in enumerate(staves)]

    if exclude_boxes:
        for reading in readings:
            reading.notes = [
                n for n in reading.notes
                if not any(
                    bx - 3 <= n.x <= bx + bw + 3 and by - 3 <= n.y <= by + bh + 3
                    for bx, by, bw, bh in exclude_boxes
                )
            ]
    return readings, list(warnings)


# ---------------------------------------------------------------------------
# Draft GABC from a reading
# ---------------------------------------------------------------------------


# How much space between two staves means a new chant has started, measured
# in staff spacings.
#
# Two staves of one chant are separated by its line of lyrics. Two chants
# are separated by lyrics AND a heading - "Antiphona 2", "AD LAUDES
# MATUTINAS" - so the gap is much larger, and on the page it is not a close
# call. Measured over the 23 pages of AR I rendered from the PDF, against
# GregoBase's own index of which chants sit on which printed page:
#
#   gaps inside a chant   3.1 to 4.1 spacings, every page, without exception
#   gaps between chants   9.0, 10.1, 10.7, 12.0, 13.1
#
# Every page GregoBase lists two chants for has exactly one gap above 9, and
# every page it lists one chant for has none. The threshold sits in the
# middle of an empty band five spacings wide, so it is not a fitted number
# in any meaningful sense.
CHANT_GAP_SPACINGS = 6.0


def chant_blocks(staves: Sequence) -> list[list[int]]:
    """Group staff indices into the chants they belong to.

    A page of an antiphonale often carries more than one chant, and until
    they are separated the page exports as a single run of notation with two
    chants concatenated - which is not a chant.

    pipeline/segment.py has an older grouping that also weighs decorated
    initials and closing double bars. It belongs to a page-geometry flow
    that nothing currently calls; this is the one on the live path, and it
    uses the signal that measured cleanly on real pages.
    """
    if not staves:
        return []
    blocks: list[list[int]] = [[0]]
    for index in range(1, len(staves)):
        previous, current = staves[index - 1], staves[index]
        spacing = max(1e-6, (previous.spacing + current.spacing) / 2.0)
        gap = (current.line_y[0] - previous.line_y[-1]) / spacing
        if gap >= CHANT_GAP_SPACINGS:
            blocks.append([index])
        else:
            blocks[-1].append(index)
    return blocks


def to_gabc_draft(readings: Sequence[StaffReading]) -> str:
    """A structured draft: clef, neume groups, and bars in reading order.

    Stacked columns become one group (a podatus reads `(gh)`), diamonds are
    uppercase, bars are their own groups. Lyrics are attached later by
    lyrics.align — without them every group is still editable by hand.
    """
    parts: list[str] = []
    clefs = [r.clef for r in readings if r.clef]
    parts.append(f"({clefs[0]})" if clefs else "(c4)")

    for reading in readings:
        elements = reading.elements()
        # Bars and written accidentals arrive already in place: elements()
        # merges them into the note order by x, so a flat lands just before
        # the note it alters. Suggestions never appear - elements() leaves
        # them out.
        i = 0
        while i < len(elements):
            element = elements[i]
            if isinstance(element, ReadBar):
                parts.append(f"({element.kind})")
                i += 1
                continue
            if isinstance(element, accidentals.Accidental):
                parts.append(f"({element.gabc})")
                i += 1
                continue
            # Consume the whole column as one group.
            column = element.column
            column_notes = []
            while i < len(elements):
                e = elements[i]
                if not isinstance(e, ReadNote) or e.column != column:
                    break
                column_notes.append(e)
                i += 1
            # Consecutive columns of ONE glyph run together; a new glyph
            # is announced. See GLYPH_SEPARATOR.
            text = gabc_tokens(column_notes)
            while i < len(elements):
                nxt = elements[i]
                if not isinstance(nxt, ReadNote):
                    break
                joiner = ("" if (nxt.glyph == column_notes[-1].glyph
                                 or not EMIT_GLYPH_SEPARATORS)
                          else GLYPH_SEPARATOR)
                run = []
                col = nxt.column
                while i < len(elements):
                    e = elements[i]
                    if not isinstance(e, ReadNote) or e.column != col:
                        break
                    run.append(e)
                    i += 1
                text += joiner + gabc_tokens(run)
                column_notes = run
            parts.append(f"({text})")
        if reading is not readings[-1]:
            parts.append("(z)")

    if parts and parts[-1] not in {"(::)", "(:)"}:
        parts.append("(::)")
    return " ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    args = parser.parse_args(argv)

    readings, warnings = read_page(args.target)
    for warning in warnings:
        print(f"note: {warning}")

    for reading in readings:
        counts = {"punctum": 0, "inclinatum": 0}
        for note in reading.notes:
            counts[note.shape] += 1
        stacked = sum(
            1 for c in set(n.column for n in reading.notes)
            if sum(1 for n in reading.notes if n.column == c) > 1
        )
        print(
            f"\nstaff {reading.index}: clef {reading.clef or '?'} "
            f"(conf {reading.clef_confidence:.2f}), "
            f"{counts['punctum']} squares, {counts['inclinatum']} diamonds, "
            f"{stacked} stacked group(s), "
            f"{len(reading.bars)} bar(s) {[b.kind for b in reading.bars]}"
        )
        for warning in reading.warnings:
            print(f"    note: {warning}")

    print(f"\ndraft:\n{to_gabc_draft(readings)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

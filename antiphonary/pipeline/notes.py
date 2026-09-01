"""Locate note heads on a staff and read off their GABC positions.

Pitch in square notation is a purely geometric fact: a note's vertical centre
sits on a line or in a space, and that position maps to a GABC letter. Geometry
is exactly what computer vision is good at and what a language model reading an
image is worst at — being one position out is the commonest transcription
error, and it is invisible to a reader who has no ruler.

So pitch is extracted here, deterministically, and the vision model is left the
parts it is genuinely better at: the Latin text, where the syllables divide,
which shape each neume is, and how tall each bar line is.

The method is deliberately simple. Note heads in this notation are solid
squares roughly one staff-space across, so eroding the ink with a square kernel
of a bit over half that size dissolves the staff lines (too thin), the bar
lines (too thin), and the hairline connectors between notes in a ligature —
leaving one blob per note head.

Usage:
    python pipeline/notes.py work/samples/eval/16215.png
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# GABC letters by half-step, low to high.
LADDER = "abcdefghijklm"

# Which letter the bottom staff line carries. The thirteen positions are
# centred on the staff: two below it (a, b), the four lines d, f, h, j with
# their interior spaces c, e, g, i, then k, l, m above. So the bottom line is
# 'd' — not 'b'. Getting this wrong shifts every pitch by a whole space while
# leaving the melodic shape intact, which makes it easy to miss.
BOTTOM_LINE_INDEX = LADDER.index("d")


@dataclass
class DetectedNote:
    """One note head found on a staff."""

    staff: int
    x: float
    y: float
    position: str      # GABC letter
    offset: float      # half-steps from the bottom line, for diagnostics
    width: int
    height: int
    stacked: int = 1   # retained for callers; template matching finds heads singly
    score: float = 0.0 # template-match strength, 0..1
    scale: float = 1.0 # head size that matched, as a multiple of a full head
    hollow: bool = False  # an outlined head (punctum cavum), not a filled one


def _nms(
    response: np.ndarray, threshold: float, min_dx: int, min_dy: int
) -> list[tuple[int, int, float]]:
    """Greedy non-maximum suppression over a template-match response map.

    Matching a head-sized box produces a broad plateau of high scores around
    each head, so the raw response holds many hits per note. Taking the
    strongest first and suppressing everything within one head of it collapses
    each plateau to a single detection.
    """
    ys, xs = np.nonzero(response >= threshold)
    if ys.size == 0:
        return []

    scores = response[ys, xs]
    order = np.argsort(-scores)
    ys, xs, scores = ys[order], xs[order], scores[order]

    kept: list[tuple[int, int, float]] = []
    taken = np.zeros(ys.size, dtype=bool)
    for i in range(ys.size):
        if taken[i]:
            continue
        y, x, s = int(ys[i]), int(xs[i]), float(scores[i])
        kept.append((x, y, s))
        # Suppress every remaining candidate inside this head's footprint.
        close = (np.abs(xs - x) < min_dx) & (np.abs(ys - y) < min_dy)
        taken |= close
    return kept


def _position_for(y: float, line_y: Sequence[float], spacing: float) -> tuple[str, float]:
    """Map a y coordinate to its GABC letter.

    `line_y` runs top to bottom, so line_y[3] is the bottom line, which
    carries BOTTOM_LINE_INDEX - position 'd'. The four lines are d f h j
    upward; each half-space above the bottom line advances one letter.
    """
    bottom = line_y[3]
    half = spacing / 2.0
    # Half-spaces above the bottom line, which carries BOTTOM_LINE_INDEX.
    steps = (bottom - y) / half
    index = int(round(steps)) + BOTTOM_LINE_INDEX
    index = max(0, min(len(LADDER) - 1, index))
    return LADDER[index], round(steps, 2)


def y_for_position(position: str, line_y: Sequence[float], spacing: float) -> float:
    """The y a GABC letter sits at - the inverse of _position_for.

    Wanted by anything that knows what position a symbol belongs on but
    not where it was drawn: the accidentals, whose own letter says which
    line or space they stand on.
    """
    index = LADDER.index(position.lower())
    steps = index - BOTTOM_LINE_INDEX
    return line_y[3] - steps * (spacing / 2.0)


# Erosion kernel as a fraction of the staff-line spacing. A note head is
# noticeably shorter than a full staff space in these renderings, so the value
# is well below the naive 1.0; it is fitted against known-correct chants by
# scripts/tune_notes.py rather than assumed.
HEAD_FRAC = 0.34

# Template-match response above which a peak counts as a note head. Fitted
# against known-correct chants by scripts/tune_notes.py, optimising F1 rather
# than recall: recall alone stays near 100% while the detector emits half again
# as many notes as exist, which is worse than useless downstream.
# Lowered from 0.86 once the two sources were measured apart. On the clean
# GregoBase renders detection is about 97% either way, but on the AR
# photographs it is recall-limited 3.4 to 1 - 116 notes missing against 34
# invented - so the threshold there was refusing real heads. Swept: 0.86
# gave the PDF pages 80.7% of matched syllables, 0.80 gives 82.5%, and 0.74
# falls back to 81.1% while costing the benchmark. 0.80 also gains a tenth
# on the corpus set and holds the benchmark.
SCORE_THRESHOLD = 0.80

# A note head's size as a fraction of the staff-line spacing. Measured from the
# Solesmes typeface (spacing 33.8px -> head 18x22px) and stable across the
# books, because it is a property of the type design rather than of the scan.
HEAD_WIDTH_RATIO = 0.53
HEAD_HEIGHT_RATIO = 0.65

# Head sizes to search for, as multiples of a full head.
#
# Not every note head is full size. A liquescent - the small head that closes
# or opens a neume - is around two thirds of one, and matching a solid box of
# full size against it scores badly by construction: TM_CCORR_NORMED measures
# how much of the window is ink, so a head that underfills the window falls
# below the threshold however clear it is on the page. Measured, liquescents
# were found at 61.2% against 96.7% for full heads, and they were the largest
# single category of missed notes on antiphons.
#
# Searching several sizes and keeping the best match per head fixes that, and
# the winning scale is itself a size measurement - a better one than testing
# the blob afterwards, since the blob of a head inside a ligature includes its
# neighbours.
#
# A dense pyramid beats a coarse one. Fitted on 180 held-out chants against
# F1: one scale scored 89.9%, three scales 94.0%, this six-scale set 94.3%.
# Sizes below ~0.55 were tried and cost more in false heads than they gained.
HEAD_SCALES = (1.0, 0.92, 0.84, 0.76, 0.68, 0.60)

# Below this scale a detection is a small head - a liquescent or initio
# debilis - rather than a full note.
MINI_SCALE_MAX = 0.85

# How much extra response a smaller template must show before it is
# believed. Without this the extra scales cost more in false positives than
# they gain in recall: a small solid box sits entirely inside a large head
# and scores perfectly there. Fitted by scripts/tune_notes.py, then
# re-checked against the alignment metric.
#
# That re-check is worth recording, because it nearly went the wrong way.
# On the 14-chant benchmark 0.16 looked best (alignment 73.5% against
# 73.0%), but on 40 held-out corpus chants 0.16 was WORSE than either
# neighbour (67.0% against 67.5%) - the benchmark gain was two syllables of
# noise. What does replicate is the note reading: every value below 0.20
# scored 97.0% pitch on the corpus against 0.20's 96.7%, and 98.4% against
# 97.8% on the benchmark. So this is set from the number that reproduces on
# unseen pages, not from the headline one.
SMALL_SCALE_PENALTY = 0.15

# The same charge again, for ranking scales against each other rather than
# for admitting them. It is a separate number because it answers a separate
# question: the threshold above asks whether a small template has found
# anything at all, and this asks which of several templates that all found
# the same head describes it best. Sharing one value was measured - raising
# SMALL_SCALE_PENALTY itself to 0.25 buys the PDF pages 41.5% to 42.3% and
# pays for it with corpus alignment 76.0% to 74.3% and the benchmark 82.7%
# to 81.3%, because the threshold half of the change refuses real small
# notes, the liquescents this scale set exists for.
RANK_SCALE_PENALTY = 0.25

# Radius within which two detections are taken to be one head, as a
# fraction of a full head's width and height respectively.
#
# The two axes need different values and that is the whole point. Searching
# several head sizes produces duplicates BESIDE a head - 74% of all false
# detections - which share its y, so the horizontal radius wants to be
# generous. But a podatus stacks two real heads at one x, half a space
# apart vertically, so the vertical radius must stay under that or genuine
# notes are swallowed. One shared radius cannot do both: raising it to
# collapse the duplicates was measured to cost more recall than it saved.
#
# 0.62 was fitted while head_height was wrong. Both radii are fractions of
# the template, so when the line-residue bug held the template a quarter too
# short on every AR staff (see the candidate filter in find_on_staff), the
# vertical radius shrank with it and 0.62 was compensating for that. With
# the height corrected, min_dy at 0.62 is 0.9 x 0.664 x 0.62 = 0.37
# spacings, comfortably under the half-spacing that separates a podatus's
# two heads but smaller than it needs to be; 0.72 puts it at 0.43, still
# under the limit and closer to it.
#
# Measured twice, at two different upstream states, and the direction holds
# both times. After the height fix: 0.52 82.1%, 0.62 84.5%, 0.68 84.8%,
# 0.72 84.9%, 0.75 84.6%, 0.80 84.6% of matched syllables on the AR pages.
# After the dropped-staff-line fix as well: 0.62 84.8%, 0.68 85.0%, 0.72
# 85.2%. The corpus set gives back a tenth, 85.2% to 85.1%, and the
# benchmark does not move.
MERGE_RATIO_X = 0.80
MERGE_RATIO_Y = 0.72

# A wider merge radius for detections at the SAME staff position was tried
# and MEASURED INERT: 40 of the 96 syllables with extra notes carry a
# doubled pitch, but sweeping that radius from 0.8 to 1.6 head-widths
# changed the alignment score by nothing at all. The doubled pitches are
# not two readings of one head sitting close together; they are further
# apart than any duplicate would be.


# Size bounds for the white space a hollow head encloses, and for the head
# around it, both as fractions of staff spacing. Fitted against the labelled
# cavum notes; see detect_hollow_heads.
HOLE_MIN_RATIO = 0.18
HOLE_MAX_RATIO = 0.75
HOLLOW_HEAD_MIN = 0.35
HOLLOW_HEAD_MAX = 1.25

# Most a hollow head's bounding box may be filled with ink. A filled
# punctum sits near 1.0; an outlined one is mostly white inside.
HOLLOW_FILL_MAX = 0.50

# Staff positions no hollow head ever occupies, from the corpus.
HOLLOW_FORBIDDEN_POSITIONS = frozenset("lm")

# How far above the top staff line, and below the bottom one, the search
# band reaches - in staff spacings.
#
# Notes really do appear outside the ruled lines, but rarely and not
# symmetrically: measured over 2.3M corpus notes, `k` carries 1.69% but
# `l` and `m` together only 0.208%, one note in 480. A band that reaches
# for them collects far more false heads than real ones, and those land
# at the START of a syllable's notes where they do most damage.
BAND_ABOVE_RATIO = 1.2
BAND_BELOW_RATIO = 1.2

# Staff positions a detection is refused outright.
#
# Narrowing the band was tried first and is the blunt version of this: it
# removed real `k` notes along with the false `l` ones. The evidence is
# positional, not geometric. Over the labelled samples, position `l` drew
# 66 false detections against 5 real - 93% wrong - while `k` drew 71 real
# to 36 false and is well worth keeping.
#
# Nor does a score threshold help: measured, true and false detections at
# `l` both sit at 1.000, so there is nothing to threshold on. What differs
# is only the prior, and the corpus gives it - `l` and `m` together are
# 0.208% of 2.3M notes, one in 480. A false note here costs more than the
# rare real one it protects, because it lands at the START of a syllable's
# notes where it displaces the whole group.
# How close to the staff's right end a trailing note must be to be judged a
# custos - the small guide glyph that previews the next line's first note.
# It is not sung, so every one that survives is a note the transcription
# invents, and Gregorio draws it automatically from the following line, so
# there is nothing lost by dropping it.
#
# Measured over 40 corpus chants and 108 staves: at 1.1 no note remains
# inside the threshold, and the nearest survivors sit in a tight band at
# 1.24 to 1.27 spacings - a population escaping by a hair rather than a
# smooth tail, which is what a glyph at a fixed distance from the edge looks
# like.
#
# "Past the closing bar" was the intended signal and was measured NOT to
# work: 49 of those 108 staves have notes to the right of their last bar and
# there are 355 such notes in total, because a chant continues past a bar
# perfectly normally. Distance from the staff's end is the signal that
# survives contact with the pages.
#
# And the tight band at 1.24 is NOT a row of escaping custos glyphs, which
# is what it looks like. Swept: 1.1 reads 98.6% of notes, 1.35 reads 96.3%,
# 1.6 reads 95.5%, 1.9 reads 94.7% - recall falls steadily while precision
# sits flat at about 94.6% throughout. Nothing spurious is being removed;
# the threshold is simply eating real final notes. 1.1 is the edge of the
# custos and the start of the music.
CUSTOS_EDGE_RATIO = 1.1

# `b` is refused for the same reason as `l` and `m`, on stronger evidence.
# Measured over the same 2.39M corpus notes it is 0.069%, one note in
# 1,439, against the 0.418% that `l` and `m` were already refused for.
# Inside Antiphonale Romanum I and II themselves it is one note in 3,299.
#
# Against that prior we emitted `b` 97 times in 1,458 notes read off the
# PDF pages - 6.7% where the books use 0.03% - and gold uses it once. The
# mechanism is not mysterious: `b` is a full spacing below the bottom line,
# which is exactly where the lyric line is printed, so the band catches the
# ascenders and capitals of the text as heads. Being at the bottom, a false
# one lands at the START of a syllable and displaces the whole group.
#
# `a`, below it again, is NOT refused. It is the rarer position to detect
# by mistake - none of those 1,458 PDF notes read as `a` - while being the
# COMMONER one to be genuine: 0.126% of the corpus against 0.069% for
# `b`. Refusing it as well was measured and moved nothing on any set, so
# the prior decides, and the prior says leave the commoner one alone.
#
# Refusing `b` costs a tenth of a point of corpus alignment - 75.1% to
# 75.0%, about seven syllables in 6,713 - and buys far more than that on
# the pages it was found on: 49.7% to 55.6% of matched syllables.
# Where to look for the clef, and how much of what is found to erase -
# both in staff spacings, measured from the staff's left edge and from the
# found component's own left edge respectively.
#
# They are deliberately different numbers. The clef sits within 2.5
# spacings of the staff start, but is itself only about 1.3 wide: measured
# on page 1 of AR I -25, read_clef puts staff 3's clef at 730 to 862, which
# is 1.28 spacings. Erasing 1.4 covers it with room to spare and stops
# short of the first neume.
# How tall a gap the vertical heal closes, in staff spacings. It exists to
# repair the slit that removing a staff line punches through a head sitting
# ON that line, so it has to exceed the line's thickness and stay well under
# the air around a head sitting IN a space.
#
# Measured over six AR pages: a staff line is 10px thick at the median and
# 12 at the 90th percentile, 0.10 to 0.12 spacings. A head in a space has
# about 36px of clear air above and below it. The old 0.28 sits at 29px,
# which is inside that air once binarisation noise and the head's serifs
# eat into it - so the heal was joining a head in a space to the lines
# either side, making a tall blob that two templates fit inside, one on
# each line.
#
# That is where the surplus notes came from: of 116 notes we wrote and gold
# did not, 99 were on lines and only 17 in spaces, while 110 notes we
# missed were mostly IN spaces. `pro` on page 1 is the clean example - one
# printed head in the space `i`, read as `hj`, the lines either side of it.
#
# 0.16 is 16px, comfortably above the 12px slit and well below the 36px air,
# and it is also where the measurement lands. Swept: 0.13 and 0.20 both read
# the benchmark at 86.1% against 0.16's 86.0%, so that set cannot separate
# them, but the PDF pages can - 0.20 falls to 76.0% of matched syllables
# against 0.16's 79.0%, and its words with right notes to 68.2% from 75.3%.
# Healing further than the slit needs starts rebuilding the bridge.
HEAL_RATIO = 0.16

CLEF_SEARCH_RATIO = 2.5
CLEF_WIDTH_RATIO = 1.4

REFUSED_POSITIONS = frozenset("bm")


def detect_hollow_heads(without_lines, staff, top: int) -> list[tuple[float, float, int, int]]:
    """Find punctum cavum heads by the hole they enclose.

    A cavum is an outlined square with white inside. Solid-box matching
    cannot see it: TM_CCORR_NORMED scores how much of the window is ink, and
    a hollow head is mostly not. That is why cavum notes were missed almost
    entirely rather than merely often.

    What a hollow head does have, and no filled glyph does, is an enclosed
    hole - so findContours with a hierarchy reports it directly. Three
    conditions keep letters out, since `o`, `a`, `e`, `p`, `d` and `b`
    enclose holes too:

      the band stops short of the lyric line (reaching into the text
      produced 121 false heads across chants containing no cavum at all);
      the hole's parent must be the size of ONE head, not a ligature; and
      the hole must sit centred in that parent, which `p` and `d` do not.

    Returns (x, y, width, height) in the full image's coordinates.
    """
    spacing = float(staff.spacing)
    contours, hierarchy = cv2.findContours(
        without_lines, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []

    found: list[tuple[float, float, int, int]] = []
    for index, contour in enumerate(contours):
        parent = hierarchy[0][index][3]
        if parent < 0:
            continue                       # an outside edge, not a hole
        x, y, w, h = cv2.boundingRect(contour)
        if not (HOLE_MIN_RATIO * spacing <= w <= HOLE_MAX_RATIO * spacing):
            continue
        if not (HOLE_MIN_RATIO * spacing <= h <= HOLE_MAX_RATIO * spacing):
            continue

        px, py, pw, ph = cv2.boundingRect(contours[parent])
        if not (HOLLOW_HEAD_MIN * spacing <= pw <= HOLLOW_HEAD_MAX * spacing):
            continue
        if not (HOLLOW_HEAD_MIN * spacing <= ph <= HOLLOW_HEAD_MAX * spacing):
            continue
        if (w * h) < 0.18 * (pw * ph):
            continue                       # not hollow enough to be one
        if abs((x + w / 2) - (px + pw / 2)) > 0.30 * pw:
            continue
        if abs((y + h / 2) - (py + ph / 2)) > 0.30 * ph:
            continue
        # The decisive test: a hollow head is mostly NOT ink. A filled head
        # that happens to enclose a speck of white fills its box almost
        # completely, and so does a letter. Measured over the labelled
        # cavum notes, this is what separates them.
        # `without_lines` holds 0/1, not 0/255 - dividing by 255 here made
        # the test inert at every threshold, which is how it first looked
        # like the fill ratio carried no information.
        patch = without_lines[py:py + ph, px:px + pw]
        if patch.size == 0:
            continue
        if float((patch > 0).mean()) > HOLLOW_FILL_MAX:
            continue
        found.append((px + pw / 2.0, top + py + ph / 2.0, pw, ph))
    return found


def detect_notes_on_staff(
    binary: np.ndarray,
    staff,
    staff_index: int,
    left_margin: float = 0.35,
    drop_custos: bool = True,
    head_frac: float = HEAD_FRAC,
    score_threshold: float = SCORE_THRESHOLD,
    scales: Sequence[float] | None = None,
    small_scale_penalty: float = SMALL_SCALE_PENALTY,
    merge_ratio: float = MERGE_RATIO_X,
    merge_ratio_y: float | None = None,
    bounds: tuple[float, float] | None = None,
) -> list[DetectedNote]:
    """Find the note heads belonging to one staff."""
    spacing = float(staff.spacing)
    height, width = binary.shape[:2]

    # Bound the band to where notes can actually sit. This is not a detail:
    # the lyric line runs directly beneath each staff, so a band that reaches
    # too far up collects the *previous* staff's words and turns every letter
    # into a phantom note. The staff lines are d, f, h, j; the reachable
    # positions are a–c below (1.5 spaces) and k–m above (1.5 spaces).
    # Above the top line only k and l are ever used in practice; reaching for
    # m as well pulls in the psalm reference printed above the staff.
    top = int(max(0, staff.line_y[0] - BAND_ABOVE_RATIO * spacing))
    bottom = int(min(height, staff.line_y[3] + BAND_BELOW_RATIO * spacing))
    band = binary[top:bottom, :]
    ink = (band < 128).astype(np.uint8)

    # Strip the staff lines before looking for heads. Opening with a long
    # horizontal kernel isolates them; removing them stops separate notes from
    # being fused into one blob by the line running through both.
    line_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(12, int(spacing * 1.8)), 1)
    )
    lines_only = cv2.morphologyEx(ink, cv2.MORPH_OPEN, line_kernel)

    # The staff lines also tell us where the staff begins and ends. Anchoring
    # the left cut here rather than at x=0 is what excludes the mode
    # annotation and the decorated initial, which live in the margin.
    # Where the caller has already measured the staff, use that. Measuring
    # it again here from `lines_only` is a WORSE measurement, not merely a
    # duplicate one: the opening kernel is 1.8 spacings wide, so on a staff
    # whose lines bow near the ends the first surviving column lands well
    # inside the music. On page 1 staff 4 this reads 717 where the lines
    # start at 286, and the left-margin cut below then erased the note over
    # `pat:`. staffread.staff_extent follows the curve; see the note there.
    if bounds is not None:
        staff_left, staff_right = float(bounds[0]), float(bounds[1])
    else:
        line_columns = np.flatnonzero(lines_only.sum(axis=0) > 0)
        if line_columns.size:
            staff_left, staff_right = float(line_columns[0]), float(line_columns[-1])
        else:
            staff_left, staff_right = 0.0, float(width)
    without_lines = cv2.subtract(ink, lines_only)
    # Removing a line punches a slit through any head sitting on it; close
    # vertically to heal that before measuring blobs.
    heal = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(3, int(spacing * HEAL_RATIO))))
    without_lines = cv2.morphologyEx(without_lines, cv2.MORPH_CLOSE, heal)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        without_lines, 8
    )
    if n_labels <= 1:
        return []

    # Head size comes from the staff spacing, not from measured blobs. The
    # ratio is a property of the typeface and is stable across books and
    # scales, whereas blob statistics collapse on a noisy scan where letters
    # fragment — and an underestimated head shrinks both the template and the
    # suppression radius, so every note is then detected several times over.
    # Measurement is still consulted, but only as a bounded correction.
    head_width = spacing * HEAD_WIDTH_RATIO
    head_height = spacing * HEAD_HEIGHT_RATIO

    # Both dimensions are bounded from below, and the height bound is not
    # decoration. Removing the staff lines leaves a crumb of residue along
    # every line it took out; a crumb is wide and a few pixels tall, so it
    # passes a width-only filter, and there are hundreds of them per staff.
    # On a render they are few and the median is unharmed, but on a
    # photograph - thicker lines, blurred edges, no two removed equally -
    # they outnumber the heads and BECOME the median.
    #
    # Measured on the real call path: the median blob on a GregoBase render
    # is 0.530 x 0.647 spacings, which is the typeface's 0.53 x 0.65 to three
    # places. On the AR pages it read 0.549 x 0.120 - a head's width and a
    # crumb's height - and the clamp below then bound on 68 staves of 68,
    # holding head_height at 0.488 spacings where the type is 0.65. Every AR
    # staff was matched with a template a quarter too short, which is what a
    # solid-box matcher least forgives: a short window fills more easily, so
    # it clears the threshold on things that are not heads, and the
    # suppression radius shrinks with it, so one head answers twice.
    #
    # With the floor the AR pages measure 0.574 x 0.664 and the clamp binds
    # on 4 staves of 68. The book prints the same head the renders do; only
    # the measurement was broken. Worth 83.0% to 84.5% of matched syllables
    # on the AR pages, with the corpus and the benchmark unmoved.
    candidates = [
        (stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        for i in range(1, n_labels)
        if stats[i, cv2.CC_STAT_WIDTH] > 0.3 * spacing
        and stats[i, cv2.CC_STAT_HEIGHT] > 0.3 * spacing
        and centroids[i][0] > staff_left + left_margin * spacing
        and stats[i, cv2.CC_STAT_HEIGHT] < 1.5 * spacing
    ]
    if len(candidates) >= 5:
        measured_w = float(np.median([c[0] for c in candidates]))
        measured_h = float(np.median([c[1] for c in candidates]))
        head_width = float(np.clip(measured_w, head_width * 0.75, head_width * 1.35))
        head_height = float(np.clip(measured_h, head_height * 0.75, head_height * 1.35))

    half = spacing / 2.0

    # Mask out the regions that are not notation before matching: the clef at
    # the head of the staff, and anything beyond its right end.
    search = without_lines.copy()
    not_notation = np.zeros(search.shape, dtype=bool)
    not_notation[:, : int(staff_left + left_margin * spacing)] = True
    not_notation[:, int(staff_right + spacing):] = True
    search[not_notation] = 0

    # Blank the clef explicitly — it is the tall glyph at the start, and it
    # partly resembles a stack of heads.
    #
    # Two bounds, both of which matter on a photographed page. Only the
    # component's OWN pixels are cleared, not its bounding rectangle, and
    # only as far right as the window it qualified under.
    #
    # Clearing the rectangle was silently eating the first neume of every
    # staff. Removing the staff lines leaves residue that bridges glyphs,
    # so on the AR pages the clef and the notes after it come back as ONE
    # component whose box runs from the clef to half a staff away - and
    # blanking that box took the notes with it. On page 1 the first
    # surviving note of staff 2 sat at x=914 with real heads at 428 to 790,
    # which is why the syllable opening each continued line came out empty
    # and the next syllable swallowed its notes.
    limit = int(staff_left + CLEF_SEARCH_RATIO * spacing)
    for label in range(1, n_labels):
        x, y, w, h, _ = stats[label]
        cx = centroids[label][0]
        if cx < limit and h > 1.35 * spacing:
            # Erase a clef's width from the component's own left edge, NOT
            # everything back to the search window. The window says where to
            # LOOK for the clef; it is not a claim about how much of the
            # page is clef, and treating it as one erases the music beside
            # it. Staff 3 of page 1 lost the note over `VOX` that way: line
            # residue bridges the clef to the first neume, so the two are
            # one component, and the window reached 255px past the clef.
            right = min(x + w, limit, int(x + CLEF_WIDTH_RATIO * spacing))
            if right <= x:
                continue
            window = search[y:y + h, x:right]
            window[labels[y:y + h, x:right] == label] = 0
            # Record the area as well as clearing the ink. Hollow heads are
            # found from `without_lines`, not from `search`, so clearing
            # pixels does not hide anything from them - the region has to be
            # named. A decorated initial is exactly this case: its outline
            # is blanked here as a tall left-edge component, and its
            # enclosed white interior was then read as a punctum cavum,
            # putting a note like `(jr)` in front of the first syllable of
            # every chant that opens on one.
            not_notation[y:y + h, x:right] = True

    # Find every note head by matching a solid rectangle the size of one head.
    # This replaces splitting blobs by height, which only ever worked for
    # vertically stacked neumes: a clivis puts its two heads side by side at
    # different heights, and a torculus mixes both directions. Matching finds
    # each head wherever it sits, so all neume shapes are handled alike.
    # A plain solid box, deliberately. A matched filter that penalises ink in
    # a ring around the head reads well on paper but fails here: heads inside
    # a ligature are joined to their neighbours, so the penalty suppresses
    # exactly the notes that are hardest to find. Measured, it dropped recall
    # from ~100% to 37%. Precision is recovered by the threshold instead.
    #
    # Matched at several head sizes, because a liquescent head underfills a
    # full-size window and scores below threshold by construction. Each scale
    # is matched separately and the results merged, so one head yields one
    # detection at whichever size fits it best.
    search_f = search.astype(np.float32)
    full_w = max(3, int(round(head_width * 0.9)))
    full_h = max(3, int(round(head_height * 0.9)))

    scored: list[tuple[float, float, float, int, int, float]] = []
    for scale in (scales if scales is not None else HEAD_SCALES):
        tw = max(3, int(round(full_w * scale)))
        th = max(3, int(round(full_h * scale)))
        if tw >= search_f.shape[1] or th >= search_f.shape[0]:
            continue
        # A smaller window is easier to fill, so it clears any given
        # threshold more readily and fires inside larger heads. Charge it
        # for that, in proportion to how much smaller it is.
        threshold = score_threshold + small_scale_penalty * (1.0 - scale)
        template = np.ones((th, tw), np.float32)
        response = cv2.matchTemplate(search_f, template, cv2.TM_CCORR_NORMED)
        peaks = _nms(response, threshold=min(0.999, threshold),
                     min_dx=max(2, int(tw * 0.62)), min_dy=max(2, int(th * 0.62)))
        for px, py, score in peaks:
            scored.append((px + tw / 2.0, py + th / 2.0, float(score),
                           tw, th, scale))

    # Merge across scales. A head that answers at more than one size is still
    # one head, so the strongest response wins the spot; ties go to the larger
    # template, which is the more specific claim.
    #
    # The small-scale charge is applied HERE as well as to the threshold
    # above, because raw score cannot rank across scales. The template is a
    # box of ones under TM_CCORR_NORMED, so a small box sitting wholly
    # inside a head correlates at exactly 1.000 while a full-size box takes
    # in some background and scores below it. Ranking on raw score
    # therefore hands every head to the SMALLEST template that fits, and
    # the tie-break on scale never gets a say.
    #
    # It showed up as head sizes: on the AR PDF pages the winning detection
    # was 0.30 of a staff spacing tall where the printed head is about
    # 0.55, against 0.50 on the flat sample pages. A template that small
    # fits inside one head at two different heights, which is where the
    # duplicated notes came from - the head over `ecce` on page 1 was found
    # twice, 34px apart on a 102px spacing, landing on two staff positions.
    #
    # Widening the radii that are supposed to catch such pairs was measured
    # first and all three ways cost more than they bought: dedup y 0.30 to
    # 0.40 took corpus alignment 75.4% to 74.3%, a scale-free head-overlap
    # test took the benchmark 83.2% to 81.6%, and MERGE_RATIO_Y 0.62 to
    # 0.75 lost on all three sets. They are downstream of the choice made
    # here.
    scored.sort(key=lambda c: (-(c[2] - RANK_SCALE_PENALTY * (1.0 - c[5])),
                               -c[5]))
    merged: list[tuple[float, float, float, int, int, float]] = []
    min_dx = max(2.0, full_w * merge_ratio)
    min_dy = max(2.0, full_h * (MERGE_RATIO_Y if merge_ratio_y is None
                                else merge_ratio_y))
    for candidate in scored:
        cx, cy = candidate[0], candidate[1]
        if any(abs(cx - k[0]) < min_dx and abs(cy - k[1]) < min_dy
               for k in merged):
            continue
        merged.append(candidate)

    # Hollow heads, which solid-box matching cannot see at all. Added only
    # where no filled detection already sits, so a head found both ways is
    # still one note.
    hollow_notes: list[tuple[float, float, int, int]] = []
    for hx, hy, hw, hh in detect_hollow_heads(without_lines, staff, top):
        row = int(hy) - top
        col = int(hx)
        if (0 <= row < not_notation.shape[0]
                and 0 <= col < not_notation.shape[1]
                and not_notation[row, col]):
            continue                 # the clef, an initial, or off the staff
        if any(abs(hx - c[0]) < min_dx and abs(hy - (c[1] + top)) < min_dy
               for c in merged):
            continue
        hollow_notes.append((hx, hy, hw, hh))

    notes: list[DetectedNote] = []
    for hx, hy, hw, hh in hollow_notes:
        position, offset = _position_for(hy, staff.line_y, spacing)
        # Measured over the whole corpus: of 713 punctum cavum notes, the
        # highest sits on `k` and none reaches `l` or `m`. A hole that high
        # is a gap in some other glyph, so it is not a note.
        if position in HOLLOW_FORBIDDEN_POSITIONS:
            continue
        notes.append(
            DetectedNote(
                staff=staff_index, x=round(float(hx), 1), y=round(float(hy), 1),
                position=position, offset=offset,
                width=int(hw), height=int(hh), score=1.0, hollow=True,
            )
        )
    for cx, cy_band, score, tw, th, scale in merged:
        cy = cy_band + top
        position, offset = _position_for(cy, staff.line_y, spacing)
        notes.append(
            DetectedNote(
                staff=staff_index, x=round(float(cx), 1), y=round(float(cy), 1),
                position=position, offset=offset,
                width=tw, height=th, score=round(float(score), 3),
                scale=round(float(scale), 3),
            )
        )

    # Reading order: left to right, but heads at essentially the same x are a
    # vertically stacked neume, which is sung bottom to top.
    notes = [n for n in notes if n.position not in REFUSED_POSITIONS]
    notes.sort(key=lambda n: (round(n.x / max(1.0, head_width * 0.7)), -n.y))

    # The custos is a guide glyph at the end of a line, previewing the first
    # note of the next line. It is not sung, so transcribing it inserts a
    # phantom note. It always sits hard against the right end of the staff,
    # past the closing bar — which is a more dependable signal than the gap
    # before it, since a melisma can leave a wide gap mid-line too.
    if drop_custos and notes:
        while notes and notes[-1].x > staff_right - CUSTOS_EDGE_RATIO * spacing:
            notes.pop()

    return notes


def detect_notes(
    image_path: Path,
    head_frac: float = HEAD_FRAC,
    score_threshold: float = SCORE_THRESHOLD,
) -> tuple[list[DetectedNote], list[str]]:
    """Detect note heads across every staff in an image."""
    original = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if original is None:
        raise ValueError(f"could not read {image_path}")

    binary = preprocess.sauvola_threshold(original)
    staves, warnings = preprocess.detect_staves(binary)

    all_notes: list[DetectedNote] = []
    for i, staff in enumerate(staves):
        all_notes.extend(
            detect_notes_on_staff(
                binary, staff, i,
                head_frac=head_frac, score_threshold=score_threshold,
            )
        )

    return all_notes, warnings


def pitch_string(notes: Sequence[DetectedNote]) -> str:
    """The detected pitches as a bare letter sequence, for comparison."""
    return "".join(n.position for n in notes)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    args = parser.parse_args(argv)

    notes, warnings = detect_notes(args.target)
    for warning in warnings:
        print(f"note: {warning}")

    by_staff: dict[int, list[DetectedNote]] = {}
    for note in notes:
        by_staff.setdefault(note.staff, []).append(note)

    for staff_index, staff_notes in sorted(by_staff.items()):
        print(f"\nstaff {staff_index}: {len(staff_notes)} note heads")
        print("  " + " ".join(n.position for n in staff_notes))

    print(f"\ntotal: {len(notes)} notes")
    print(f"pitches: {pitch_string(notes)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

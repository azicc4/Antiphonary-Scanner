"""Name the NEUME each note belongs to - porrectus, clivis, torculus and kin.

A note head tells you its own shape; it does not tell you what figure it
is part of. The porrectus is the clearest case: its first two notes are
not drawn as heads at all but as one thick diagonal ribbon - a swoosh -
descending from the first note's position to the second's, with the third
note squared on above the ribbon's end. Reading the heads alone therefore
reports three ordinary puncta and loses the fact that they are one
gesture.

Figures are identified from two things:

  GROUPING - which neighbouring notes belong to one glyph, decided by the
  horizontal gap between heads with a DIFFERENT threshold each way (see
  GLYPH_GAP_RATIO). Ink connectivity was measured as an alternative and
  scored lower, and requiring it on top of proximity was worse still.

  CONTOUR - the up/down pattern inside a glyph. This is what names the
  figure, and it is exact: a descent then an ascent is a porrectus and
  nothing else is.

Grouping affects only what a figure is CALLED. The transcribed pitches
come from staffread and are untouched by anything here, so a mis-grouped
neume mislabels a gesture without corrupting the GABC.

The porrectus family, as the printed forms run:

  two notes    a descent. The first note carries a stem down its left
               side and a second stem down its right, and that right stem
               runs into the second note. Conventionally a CLIVIS; it is
               the two-note member of this family of shapes.
  three notes  the swoosh proper. A vertical line at the top left marks
               the first note - there is no square there. The ribbon
               sweeps down to the right, ending at the second note. The
               third note is a square sitting above that end, joined by a
               stem on its right. PORRECTUS.
  four notes   as the three-note form, but the third note hangs from a
               stem on its LEFT - so it sits beside the ribbon's end
               rather than directly above it - and that note's right stem
               becomes the fourth note's left stem. PORRECTUS FLEXUS.

`trace_swoosh` looks for the ribbon itself. It is used only to CONFIRM a
porrectus the contour has already found, never to propose one. Measured
alone it finds a third of the ribbons and is right about a third of the
times it fires - not enough to detect with - but when it does fire it
puts the first note on the right staff position 91% of the time. So it is
reliable about WHERE the note is and unreliable about WHETHER there is
one, which is exactly the split between confirming and proposing.

The standing limitation, and it is the important one: a porrectus's first
note has no square head, so the head detector finds it only 81% of the
time against 94% for ordinary notes. When it is missed the 'du' contour
cannot form and the figure is lost no matter how the grouping is tuned.
Closing that gap means promoting the ribbon trace into a note SOURCE -
inserting the tip as a detected note - which needs its precision raised
first, or it would inject spurious notes into the transcription.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pipeline import notes as notes_mod

# How near in x two heads must be to count as one glyph, as a fraction of
# staff spacing. The threshold depends on DIRECTION, and that asymmetry is
# worth more than any single value.
#
# A podatus's two heads ascend and sit on almost the same x. A ribbon's two
# ends descend and are separated by the swoosh's whole width - measured at
# 1.9 spacings in chant 16181, because the swoosh IS that distance. One
# uniform threshold has to choose which to serve: 0.55 scored 77.7% on
# figures but found no porrectus at all, while 0.85 found 60% of them and
# fell to 74.9% by swallowing neighbouring podatus figures.
#
# Giving descending pairs their own, wider threshold serves both: measured
# 80.2% on figures with 70% porrectus recall - better than either uniform
# setting on both counts.
#
# Both were re-fitted once these stopped being naming-only and began
# deciding where the emitter writes a `/`. Against
# scripts/evaluate_porrectus.py over 60 corpus chants, the ascending
# threshold scored 4 figures right at 0.50, 6 at 0.70, and 6 at 0.90 and
# above - but 0.90 also merged so much that precision fell from 33.3% to
# 21.4%, writing 28 figures where the page has 22. The descending one, on
# the benchmark, scored 2 right at 0.85 and 3 from 1.6 up; a ribbon's two
# ends were measured at 1.9 spacings apart, so the old 0.85 was splitting
# the very figure the wider threshold exists to hold together. Alignment
# was 82.0% at every value of both - see the note on separators being free.
GLYPH_GAP_RATIO = 0.70
DESCENDING_GAP_RATIO = 1.6



# How much of a climb, and how much horizontal reach, a traced run must show
# before it is believed to be a ribbon - both as fractions of staff spacing.
#
# These gate how OFTEN the trace fires, and firing is the whole problem: the
# porrectus's first note has no square head, so when the trace misses it the
# note is simply absent and the figure cannot form. Measured over 180 corpus
# chants, a missing first note is the single commonest reason a porrectus is
# lost - 13 of 47 misses, more than duplicates or grouping.
#
# They can be loosened further than they look, because they are not what
# keeps the output honest. recover_ribbon_notes filters every proposal by
# CONTOUR afterwards - the tip must land where no note sits, above the note
# the ribbon falls into, and that note must turn back up inside the same
# glyph - and that filter measured 100% precision on proposals the raw trace
# got right only 7 times in 39. Precision is the filter's job; these two are
# free to buy recall.
# Kept, unused, with the measurement that retired it.
#
# The idea was to stop FOLLOWING the ribbon and start TESTING it: a ribbon
# is a straight thick diagonal between two known points, so ask what
# fraction of that straight run has ink under it. It is a good idea and it
# does not work, and the control is what shows why.
#
# Using gold to say exactly where a lost first note belongs - 23 of them
# over 40 corpus chants - coverage from the true tip down to the landing
# note has a median of 0.54, and 21.7% of them clear 0.80. Running the
# identical test MIRRORED, aimed to the right of the landing note where no
# ribbon can possibly be, gives a median of 0.54 and 21.7% clearing 0.80.
# The two distributions are indistinguishable. Coverage along a segment
# carries no information about whether a ribbon is there; at any useful
# tolerance it is measuring the other ink on the staff.
#
# Wired up end to end it inserted notes that completed no figure and cost
# 0.2 of alignment, which is exactly what a signal-free test should do.
RIBBON_COVERAGE_MIN = 0.80

# How far above the landing note to look for the tip, in staff steps, and
# how far left, in spacings. A porrectus falls two positions more often than
# any other interval, and the ribbon was measured at 1.9 spacings wide.
RIBBON_TIP_STEPS = (2, 3, 4)
RIBBON_TIP_SPANS = (0.9, 1.2, 1.5, 1.8, 2.1)

RIBBON_MIN_CLIMB = 0.40
RIBBON_MIN_SPAN = 0.70

LADDER = "abcdefghijklm"
_STEP = {c: i for i, c in enumerate(LADDER)}

# Contour -> figure name. One letter per interval: 'u' rise, 'd' fall,
# 's' same pitch.
CONTOURS = {
    "":     "punctum",
    "u":    "podatus",
    "d":    "clivis",
    "s":    "distropha",
    "uu":   "scandicus",
    "dd":   "climacus",
    "ud":   "torculus",
    "du":   "porrectus",
    "ss":   "tristropha",
    "dud":  "porrectus flexus",
    "udu":  "torculus resupinus",
    "uud":  "scandicus flexus",
    "ddu":  "climacus resupinus",
    "uuu":  "scandicus",
    "ddd":  "climacus",
    "dudu": "porrectus flexus resupinus",
}


def has_ribbon(contour: str) -> bool:
    """Are this glyph's first two notes drawn as the swoosh?

    Keyed on the contour, not on a list of figure names. The ribbon is
    what a descent-then-ascent looks like when it opens a glyph, whatever
    the rest of the glyph goes on to do — so any contour beginning 'du'
    carries one, including compounds this table does not name.
    """
    return contour.startswith("du")


@dataclass
class Figure:
    """One neume: the notes that make it, and what it is called."""
    name: str
    notes: list = field(default_factory=list)
    contour: str = ""
    swoosh_confirmed: bool = False

    @property
    def size(self) -> int:
        return len(self.notes)


def contour_of(notes) -> str:
    """Up/down/same pattern across a glyph's notes."""
    steps = [_STEP.get(n.position.lower(), -1) for n in notes]
    return "".join(
        "u" if b > a else "d" if b < a else "s"
        for a, b in zip(steps, steps[1:])
    )


def name_for(notes) -> tuple[str, str]:
    """(figure name, contour) for one glyph's notes."""
    contour = contour_of(notes)
    name = CONTOURS.get(contour)
    if name is not None:
        # A three-note rise whose middle note is an oriscus is a salicus,
        # not a plain scandicus - the head's shape changes the figure.
        if name == "scandicus" and len(notes) == 3 and notes[1].shape == "oriscus":
            return "salicus", contour
        if name in ("distropha", "tristropha") and notes[0].shape != "stropha":
            return "repercussion", contour
        return name, contour
    if contour and set(contour) <= {"u"}:
        return "scandicus", contour
    if contour and set(contour) <= {"d"}:
        return "climacus", contour
    return "compound neume", contour


def group_notes(notes, spacing: float) -> list[list]:
    """Split one staff's notes into glyphs.

    Notes stacked at one x (a podatus) fall into a single glyph already,
    since their gap is near zero. Descending pairs are allowed a wider gap,
    because a porrectus's first two notes are the two ends of the ribbon
    and so sit much further apart than any ordinary glyph's heads.

    Requiring unbroken ink between the widest joins was tried and
    measured: it rejects the very porrectus joins it was meant to protect,
    taking porrectus recall from 70% to nothing, because the ribbon's thin
    tail does not survive line removal cleanly enough to bridge every
    column. The direction rule alone does better.
    """
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.x, -n.y))
    groups = [[ordered[0]]]
    for previous, note in zip(ordered, ordered[1:]):
        gap = abs(note.x - previous.x) / spacing
        descending = note.y > previous.y
        limit = DESCENDING_GAP_RATIO if descending else GLYPH_GAP_RATIO
        if gap < limit:
            groups[-1].append(note)
        else:
            groups.append([note])
    return groups


def _runs_in(ink, col, lo, hi):
    """(top, bottom) of every ink run in one column, between rows lo..hi."""
    column = ink[lo:hi, col]
    if not column.any():
        return []
    out, start = [], None
    for i, value in enumerate(column):
        if value and start is None:
            start = i
        elif not value and start is not None:
            out.append((lo + start, lo + i - 1))
            start = None
    if start is not None:
        out.append((lo + start, lo + len(column) - 1))
    return out


def _walk(ink, start_col, start_row, x, y, spacing, up, down, span):
    """One leftward walk of the connected ink from a single start point."""
    lo = max(0, int(y - up * spacing))
    hi = min(ink.shape[0], int(y + down * spacing))
    if start_col < 1 or hi <= lo:
        return None
    here = [
        r for r in _runs_in(ink, start_col, lo, hi)
        if r[0] - 2 <= start_row <= r[1] + 2
    ]
    if not here:
        return None

    run = here[0]
    col = start_col
    tops = [(col, run[0])]
    limit = max(1, int(x - span * spacing))
    while col > limit:
        col -= 1
        overlapping = [
            r for r in _runs_in(ink, col, lo, hi)
            if not (r[1] < run[0] - 2 or r[0] > run[1] + 2)
        ]
        if not overlapping:
            break
        run = min(overlapping, key=lambda r: abs(r[0] - run[0]))
        tops.append((col, run[0]))

    if len(tops) < 5:
        return None
    end_col, end_top = min(tops, key=lambda t: t[1])
    return {
        "climb": (tops[0][1] - end_top) / spacing,
        "span": (tops[0][0] - end_col) / spacing,
        "x": float(end_col),
        "y": float(end_top),
    }


def trace_swoosh(ink, x, y, spacing, up=2.4, down=0.7, span=2.8,
                 min_climb=None, min_span=None):
    """Follow the ribbon leftward and upward from the note it lands on.

    Three earlier approaches are recorded so they are not retried. A global
    morphological opening for diagonals drowns in the lyric line, which is
    full of diagonal strokes, and an opening strong enough to reject them
    also breaks the ribbon (best measured F1 34%). Following the ink's top
    edge across the staff band wanders onto unrelated notes higher up. And
    following the connected run with a height limit aborts immediately,
    because the ribbon legitimately merges with the third note's square.

    What works is following the connected run with no height limit,
    bounded to a window measured from the anchor. The remaining failure
    was anchor sensitivity: a single start point one third of a spacing
    left of the reported head centre lands in a blank column whenever the
    head's centre is slightly off, which is common at a ribbon end where
    there is no square head to centre on. So a small grid of start points
    is tried and the longest climb wins.
    """
    min_climb = RIBBON_MIN_CLIMB if min_climb is None else min_climb
    min_span = RIBBON_MIN_SPAN if min_span is None else min_span
    best = None
    for dx in (0.15, 0.30, 0.45, 0.60, 0.80):
        for dy in (0.0, -0.25, 0.25):
            found = _walk(
                ink,
                int(round(x - dx * spacing)), int(round(y + dy * spacing)),
                x, y, spacing, up, down, span,
            )
            if found is None:
                continue
            if best is None or found["climb"] > best["climb"]:
                best = found
    if best is None or best["climb"] < min_climb or best["span"] < min_span:
        return None
    return best


def segment_coverage(ink, x0, y0, x1, y1, tol=3, samples=24) -> float:
    """What fraction of the straight run from (x0,y0) to (x1,y1) has ink.

    Sampled rather than walked, and tolerant of a few rows either way, so a
    ribbon that is broken - by a staff line taken out from under it, or by
    the scan - still reads as present. That is the whole point: presence is
    a much easier question than connectivity, and it is the one that decides
    whether a porrectus is there.
    """
    height, width = ink.shape
    hit = 0
    for i in range(samples):
        t = i / (samples - 1)
        x = int(round(x0 + t * (x1 - x0)))
        y = int(round(y0 + t * (y1 - y0)))
        if not 0 <= x < width:
            continue
        lo, hi = max(0, y - tol), min(height, y + tol + 1)
        if lo < hi and ink[lo:hi, x].any():
            hit += 1
    return hit / samples


def recover_ribbon_notes(notes, spacing, line_y, ink,
                         trace_ink=None) -> list[tuple[float, float, str]]:
    """Ribbon tips that no detected note covers - the porrectus's lost first note.

    A porrectus's first note has no square head; it is the top-left end of
    the ribbon. The head detector therefore cannot find it, and when it is
    missed the 'du' contour never forms and the figure is lost.

    Promoting the trace into a note SOURCE is only safe with a filter, and
    the filter that works is the resulting CONTOUR rather than anything
    about the ink. A ribbon runs from a high note down to a low one and a
    porrectus turns back up after it, so an inserted tip must sit ABOVE the
    note the ribbon lands on, and that note must be followed, inside the
    same glyph, by a higher one. Anything else is not a porrectus whatever
    the ink looked like.

    Measured over the shape and benchmark sets: the raw trace proposes 39
    tips and only 7 are real. Requiring the tip to land where no note
    already sits, and to complete a porrectus contour, leaves only correct
    proposals - 100% precision - at the cost of firing rarely. That is the
    right side to err on: a wrong note corrupts the transcription, while a
    missed one leaves it where it already was.
    """
    if ink is None or len(notes) < 2:
        return []
    if trace_ink is None:
        trace_ink = ink
    ordered = sorted(notes, key=lambda n: n.x)
    out = []
    for index, note in enumerate(ordered):
        traced = trace_swoosh(trace_ink, note.x, note.y, spacing)
        if traced is None:
            continue
        tip_x = traced["x"]
        tip_y = traced["y"] + 0.32 * spacing
        if any(
            abs(o.x - tip_x) < 0.6 * spacing and abs(o.y - tip_y) < 0.8 * spacing
            for o in ordered
        ):
            continue                      # a note is already there
        position, _ = notes_mod._position_for(tip_y, line_y, spacing)
        here = _STEP.get(note.position.lower(), -1)
        tip = _STEP.get(position.lower(), -1)
        if tip <= here:
            continue                      # the ribbon must descend into it
        if index + 1 >= len(ordered):
            continue
        following = ordered[index + 1]
        if abs(following.x - note.x) > 1.2 * spacing:
            continue                      # the turn must be in this glyph
        if _STEP.get(following.position.lower(), -1) <= here:
            continue                      # and it must turn back up
        out.append((tip_x, tip_y, position))
    return out


def read_figures(notes, spacing, ink=None) -> list[Figure]:
    """Every neume on one staff, named, in printed order."""
    out = []
    for group in group_notes(notes, spacing):
        name, contour = name_for(group)
        figure = Figure(name=name, notes=group, contour=contour)
        if ink is not None and has_ribbon(contour) and len(group) >= 2:
            second = group[1]
            figure.swoosh_confirmed = (
                trace_swoosh(ink, second.x, second.y, spacing) is not None
            )
        out.append(figure)
    return out

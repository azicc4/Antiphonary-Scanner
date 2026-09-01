"""Find accidentals - the flat, natural and sharp signs standing on the staff.

An accidental is not a note. It is a sign placed before the note it alters,
on the staff position it applies to, and it is never sung. That has two
consequences the engine has to respect:

  it must be READ, or the transcription is wrong about pitch - a flat runs
  until the next bar line, so missing one mis-sings every following note on
  that position; and

  it must not be COUNTED as a note. GABC writes a flat as a position letter
  plus `x` (`ixhg` = flat on i, then h and g), and the parser models that as
  its own Note object carrying an `accidental`. So gold note counts include
  accidentals, and every undetected flat reads as a missed note.

Frequency, measured over the 2.3M-note corpus: flats are 0.83% of notes but
appear in 32.6% of chants; naturals 0.05% and 3.7%; sharps 0.01% and 0.2%.
The flat is the one that matters.

Detection is template matching, as for the clefs and the decorated initials
and for the same reason: these are rendered glyphs from one font, identical
wherever they appear. The vertical position is then read off the staff the
same way a note's is, since an accidental sits on a line or a space exactly
as a note does.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from pipeline import notes as notes_mod

DATA_DIR = Path(__file__).resolve().parent / "data"
TEMPLATE_META = DATA_DIR / "accidental_templates.json"

# Templates are stored at this staff spacing so matching is scale-free.
REF_SPACING = 32.0

# GABC suffix for each sign.
SUFFIX = {"flat": "x", "natural": "y", "sharp": "#"}

# Correlation below which a match is not believed. Fitted by
# scripts/build_accidental_templates.py against the labelled samples.
DEFAULT_THRESHOLD = 0.62


@dataclass
class Accidental:
    """One accidental sign found on a staff."""
    kind: str               # 'flat' | 'natural' | 'sharp'
    x: float
    y: float
    position: str           # the staff position it stands on
    score: float

    @property
    def gabc(self) -> str:
        return f"{self.position}{SUFFIX[self.kind]}"


_templates: dict | None = None


def _load() -> dict:
    """Template images keyed by kind, or an empty dict if none are built."""
    global _templates
    if _templates is not None:
        return _templates
    _templates = {}
    if not TEMPLATE_META.exists():
        return _templates
    meta = json.loads(TEMPLATE_META.read_text(encoding="utf-8"))
    for kind, entry in meta.get("kinds", {}).items():
        path = DATA_DIR / entry["file"]
        sheet = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if sheet is None:
            continue
        # The file is a vertical strip of EXEMPLARS, not one averaged
        # template. A median blurs a glyph whose printed width varies, and
        # the blur is what collapsed flat detection: true flats correlate
        # 0.84-0.96 against a median, but so do false positives, and no
        # threshold separates them. Matching each example and taking the
        # best restores the gap - the same fix that lifted the oriscus.
        height = int(entry["size"][1])
        count = max(1, sheet.shape[0] // height)
        images = [sheet[i * height:(i + 1) * height] for i in range(count)]
        negatives = []
        neg_file = entry.get("negatives")
        if neg_file:
            neg_sheet = cv2.imread(str(DATA_DIR / neg_file), cv2.IMREAD_GRAYSCALE)
            if neg_sheet is not None:
                n = max(1, neg_sheet.shape[0] // height)
                negatives = [
                    neg_sheet[i * height:(i + 1) * height] for i in range(n)
                ]
                negatives = [im for im in negatives if im.shape[0] == height]

        _templates[kind] = {
            "images": [im for im in images if im.shape[0] == height],
            # Two-class competition against note-head patches was tried
            # here - the fix that settled the C and F clefs - and MEASURED
            # HARMFUL: subtracting the best head response drove every kind
            # to 0% F1, because a head scores highly almost everywhere on a
            # staff and the subtraction removes the sign's own peak along
            # with the noise. Left disabled, and recorded so it is not
            # retried. The list is normally empty.
            "negatives": negatives,
            # Where the sign's own staff position sits inside the template,
            # as a fraction of its height. A flat's bowl hangs BELOW the
            # line it names, so the anchor is not the patch's centre.
            "anchor": float(entry.get("anchor", 0.5)),
            "threshold": float(entry.get("threshold", DEFAULT_THRESHOLD)),
        }
    return _templates


def available() -> bool:
    return bool(_load())


def kinds() -> list[str]:
    return sorted(_load())


# Kinds that may never change the transcription, whatever the fitted
# numbers say.
#
# The fitter judges each kind on its own examples and auto-applies anything
# clearing precision 0.60. That is the right rule in general and the wrong
# one for the sharp, because it cannot see WHICH BOOK the page came from.
# Counted over the whole GregoBase corpus, sharps occur in 37 chants of
# 18,762 (0.17%) and in NONE of Antiphonale Romanum I or II - the two books
# this pipeline reads. Every sharp it could fire on a page of those books
# is therefore false by construction, and a false accidental costs twice:
# it writes a mark that is not there and deletes the note whose head the
# sign was matched on.
#
# The 26 sharps the fitter measured all came from work/samples/accidentals,
# a set assembled on purpose to contain accidentals. Every other sample set
# - corpus, eval, shapes, shapes2, gregobase - holds flats and nothing else.
NEVER_AUTO = frozenset({"sharp"})


def auto_kinds() -> set[str]:
    """Kinds trusted enough to change the transcription.

    A kind is auto-applied only when its fitted precision justifies it AND
    it is a sign these books actually use - see NEVER_AUTO.
    The rest are SUGGESTIONS: shown in the viewer, never written to the
    GABC and never allowed to remove a note. That distinction is not
    cosmetic - applying the flat at its fitted threshold detected 35 signs
    on one page of chant 16181 and deleted half the notes, because every
    accepted sign claims the head it sits on.
    """
    if not TEMPLATE_META.exists():
        return set()
    meta = json.loads(TEMPLATE_META.read_text(encoding="utf-8"))
    return {
        kind for kind, entry in meta.get("kinds", {}).items()
        if entry.get("auto_apply") and kind not in NEVER_AUTO
    }


def is_auto(accidental: "Accidental") -> bool:
    return accidental.kind in auto_kinds()


def find_on_staff(
    band: np.ndarray, staff, staff_left: float, staff_right: float,
    exclude_xs: list[float] | None = None,
) -> list[Accidental]:
    """Every accidental sign on one staff, left to right.

    `band` is ink with the staff lines removed - noteshapes.strip_lines -
    and must be, because the templates are cut the same way. Left in, a
    ruled line runs straight through the sign: the first templates built
    from raw ink came out three times too wide, mostly staff line.

    `exclude_xs` are x positions of things that are definitely NOT
    accidentals - the clef, say. It is deliberately not fed the note
    heads. That was tried and it removed the true positives: the head
    detector claims the accidental glyph itself as a note, so a real flat
    sits 0.02 spacings from a "head" and every one was filtered away. The
    relationship runs the other way, and the caller resolves it - see
    `claimed_note_xs`.
    """
    library = _load()
    if not library:
        return []

    spacing = float(staff.spacing)
    scale = REF_SPACING / spacing
    # Search the staff band with a margin: an accidental can sit a space
    # above or below the ruled lines.
    top = max(0, int(staff.line_y[0] - 1.8 * spacing))
    bottom = min(band.shape[0], int(staff.line_y[3] + 1.8 * spacing))
    left = max(0, int(staff_left))
    right = min(band.shape[1], int(staff_right + spacing))
    if bottom - top < 8 or right - left < 8:
        return []

    window = band[top:bottom, left:right]
    small = cv2.resize(window, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    found: list[Accidental] = []
    for kind, entry in library.items():
        best_response = None
        shape = None
        for template in entry["images"]:
            if small.shape[0] < template.shape[0] or small.shape[1] < template.shape[1]:
                continue
            response = cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)
            if best_response is None:
                best_response, shape = response, template.shape
            else:
                rows = min(best_response.shape[0], response.shape[0])
                cols = min(best_response.shape[1], response.shape[1])
                best_response = np.maximum(best_response[:rows, :cols],
                                           response[:rows, :cols])
        if best_response is None:
            continue

        # Subtract the best note-head response at the same place, so the
        # score is how much more this looks like the sign than like a head.
        if entry.get("negatives"):
            worst = None
            for template in entry["negatives"]:
                if (small.shape[0] < template.shape[0]
                        or small.shape[1] < template.shape[1]):
                    continue
                response = cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)
                if worst is None:
                    worst = response
                else:
                    rows = min(worst.shape[0], response.shape[0])
                    cols = min(worst.shape[1], response.shape[1])
                    worst = np.maximum(worst[:rows, :cols], response[:rows, :cols])
            if worst is not None:
                rows = min(best_response.shape[0], worst.shape[0])
                cols = min(best_response.shape[1], worst.shape[1])
                best_response = best_response[:rows, :cols] - worst[:rows, :cols]

        ys, xs = np.where(best_response >= entry["threshold"])
        for ry, rx in zip(ys, xs):
            score = float(best_response[ry, rx])
            # Back to page coordinates, anchoring on the position the sign
            # names rather than the top-left of the patch.
            px = left + (rx + shape[1] / 2.0) / scale
            py = top + (ry + shape[0] * entry["anchor"]) / scale
            found.append(Accidental(kind=kind, x=px, y=py, position="", score=score))

    found = _suppress(found, spacing)

    if exclude_xs:
        found = [
            a for a in found
            if all(abs(a.x - x) > 0.55 * spacing for x in exclude_xs)
        ]

    for accidental in found:
        accidental.position, _ = notes_mod._position_for(
            accidental.y, staff.line_y, spacing
        )
    found.sort(key=lambda a: a.x)
    return found


# The four staff lines, bottom to top, as GABC position letters. The spaces
# between them are the letters in between, so one letter is one scale step.
# Named for what it holds rather than for the count of lines,
# which preprocess already calls STAFF_LINES.
LINE_POSITIONS = {1: "d", 2: "f", 3: "h", 4: "j"}


def flat_positions(clef: str) -> frozenset:
    """The staff positions a flat may legally stand on under this clef.

    Chant takes an accidental on B and almost nowhere else, so where B
    falls is a constraint on where a flat can be - and where B falls is
    fixed by the clef. A c-clef names its line DO and an f-clef names its
    line FA; B is one step below DO, four below FA, and repeats every
    seventh letter.

    This is worth having because the flat detector's problem is precision,
    not recall: it finds 84% of real flats and a great many other things
    besides, since a virga's head and stem look much like a flat's bowl and
    stem. Only about two of the thirteen positions can carry a flat, so the
    rule throws out most of what is wrong while keeping nearly all of what
    is right.

    Checked against every flat in the GregoBase corpus - 19,416 of them
    over 18,655 chants, following clef changes within a chant rather than
    assuming the first clef holds - the rule accounts for 96.5%.

    What it bought, refitting each time: flat precision was under 4%, which
    is why the flat was a suggestion and never written. This rule took it to
    41.5%, and requiring the altered note at the sign's own height as well
    (see keep_in_context) took it to 66.7% at 61.5% recall - past the 0.60
    the fitter demands before a kind may change the transcription.

    An unreadable clef constrains nothing, which is the safe answer: it
    leaves the threshold to do the work alone, as it did before.
    """
    if len(clef) < 2 or clef[0] not in "cf" or not clef[-1].isdigit():
        return frozenset("abcdefghijklm")
    line = int(clef[-1])
    if line not in LINE_POSITIONS:
        return frozenset("abcdefghijklm")
    root = ord(LINE_POSITIONS[line]) - (1 if clef[0] == "c" else 4)
    return frozenset(
        chr(root + 7 * step) for step in range(-3, 4)
        if ord("a") <= root + 7 * step <= ord("m")
    )


def keep_in_context(found: list[Accidental], notes, spacing: float,
                    clef: str = "") -> list[Accidental]:
    """Drop signs that nothing follows, or that stand where none can.

    An accidental is never free-standing: it alters the notes after it, so
    a note must follow it on the same staff, close by and to the right.
    Exemplar matching finds nearly every real flat (84% recall measured)
    but fires on a great deal else besides - a virga's head and stem look
    much like a flat's bowl and stem - and this is what separates them,
    the same way "diamonds never stack" separates the note shapes.

    A flat is also constrained in WHERE it may stand. Chant flattens B and
    almost nothing else, and the clef fixes where B falls, so a flat on any
    other position is a false one. See flat_positions. Given no clef the
    test is skipped rather than guessed at.

    The sign's own glyph is often claimed as a note too, so a head sitting
    exactly on the sign does not count as the note that follows it.
    """
    allowed = flat_positions(clef) if clef else None
    kept = []
    for accidental in found:
        if (allowed is not None and accidental.kind == "flat"
                and accidental.position and accidental.position not in allowed):
            continue
        # The note it alters stands immediately to its right AND at its own
        # height: a sign is drawn on the line or space of the pitch it
        # changes, right before the note that takes it. Requiring the height
        # as well as the side is what makes the test bite - a false sign has
        # to find a note at exactly its own position to survive, and most
        # cannot.
        follower = any(
            0.30 * spacing < (n.x - accidental.x) < 2.2 * spacing
            and abs(n.y - accidental.y) <= 0.45 * spacing
            for n in notes
        )
        if follower:
            kept.append(accidental)
    return kept


def claimed_note_xs(
    found: list[Accidental], notes, spacing: float
) -> set[int]:
    """ids of notes that are really an accidental the head detector claimed.

    An accidental is not sung, so leaving it in the note list adds a
    phantom note and shifts every syllable after it. Each accepted sign
    takes at most one head - the nearest within half a spacing - so a real
    note that merely stands close to a flat is not swallowed.
    """
    taken: set[int] = set()
    for accidental in found:
        candidates = [
            n for n in notes
            if id(n) not in taken
            and abs(n.x - accidental.x) < 0.5 * spacing
            and abs(n.y - accidental.y) < 1.2 * spacing
        ]
        if candidates:
            nearest = min(candidates, key=lambda n: abs(n.x - accidental.x))
            taken.add(id(nearest))
    return taken


def _suppress(found: list[Accidental], spacing: float) -> list[Accidental]:
    """Keep the best match in each neighbourhood.

    Template matching answers strongly on several adjacent pixels and, at
    a shared position, for more than one kind - a natural and a sharp are
    similar enough that both can fire. Highest score wins the spot.
    """
    kept: list[Accidental] = []
    for candidate in sorted(found, key=lambda a: -a.score):
        if any(
            abs(candidate.x - k.x) < 0.7 * spacing
            and abs(candidate.y - k.y) < 1.1 * spacing
            for k in kept
        ):
            continue
        kept.append(candidate)
    return kept

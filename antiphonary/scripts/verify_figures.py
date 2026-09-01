"""Verify neume-figure recognition: contours, grouping, and the ribbon trace.

Three things are checked.

  1. Every contour names the figure it should. This is pure lookup and must
     be exact - a descent then an ascent is a porrectus and nothing else.

  2. Grouping splits notes into glyphs where it should. A porrectus whose
     three notes land in two glyphs is not a porrectus any more.

  3. The ribbon trace finds a synthetic swoosh and rejects a plain square.
     The trace is the only part of this that touches pixels, and it is the
     part that most easily rots silently.

Every figure the engine can name must also be documented, since the
viewer looks entries up by the name the engine reports.

Usage:
    python scripts/verify_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipeline import figures, staffread  # noqa: E402

NEUMES = Path(__file__).resolve().parent.parent / "pipeline" / "data" / "neumes.json"


class FakeNote:
    """Minimal stand-in for a ReadNote, for contour and grouping tests."""

    def __init__(self, x, y, position, shape="punctum"):
        self.x = x
        self.y = y
        self.position = position
        self.shape = shape


def line_of(pitches, spacing=30.0, gap=0.6, shape="punctum"):
    """Notes spaced a fixed fraction of a spacing apart, one glyph's worth."""
    return [
        FakeNote(i * gap * spacing, 0.0, p, shape)
        for i, p in enumerate(pitches)
    ]


# (pitches, expected figure)
CONTOUR_CASES = [
    ("g",     "punctum"),
    ("gh",    "podatus"),
    ("hg",    "clivis"),
    ("hgh",   "porrectus"),
    ("hghg",  "porrectus flexus"),
    ("hghgh", "porrectus flexus resupinus"),
    ("ghg",   "torculus"),
    ("ghgh",  "torculus resupinus"),
    ("fgh",   "scandicus"),
    ("hgf",   "climacus"),
    ("fghg",  "scandicus flexus"),
    ("hgfg",  "climacus resupinus"),
    ("gg",    "repercussion"),
]


def synthetic_swoosh(spacing=30):
    """A page-like image with one ribbon: a thick descending diagonal."""
    h, w = int(6 * spacing), int(8 * spacing)
    img = np.zeros((h, w), np.uint8)
    x0, y0 = int(2.0 * spacing), int(2.0 * spacing)
    x1, y1 = int(4.0 * spacing), int(3.5 * spacing)
    cv2.line(img, (x0, y0), (x1, y1), 255, int(0.45 * spacing))
    return img > 0, (x1, y1), (x0, y0)


def synthetic_square(spacing=30):
    h, w = int(6 * spacing), int(8 * spacing)
    img = np.zeros((h, w), np.uint8)
    cx, cy = int(4.0 * spacing), int(3.0 * spacing)
    half_w, half_h = int(0.27 * spacing), int(0.33 * spacing)
    img[cy - half_h:cy + half_h, cx - half_w:cx + half_w] = 255
    return img > 0, (cx, cy)


def main() -> int:
    failures: list[str] = []

    def check(label, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    print("contour naming")
    for pitches, expected in CONTOUR_CASES:
        got, contour = figures.name_for(line_of(pitches))
        check(f"{pitches} -> {expected}", got == expected,
              f"contour {contour!r}, got {got!r}")

    print("\ncontour naming depends on head shape where it should")
    salicus = line_of("fgh")
    salicus[1].shape = "oriscus"
    got, _ = figures.name_for(salicus)
    check("fgh with an oriscus middle is a salicus", got == "salicus", got)
    got, _ = figures.name_for(line_of("fgh"))
    check("fgh with plain heads is a scandicus", got == "scandicus", got)

    strophae = line_of("gg", shape="stropha")
    got, _ = figures.name_for(strophae)
    check("gg of strophae is a distropha", got == "distropha", got)
    got, _ = figures.name_for(line_of("gg"))
    check("gg of plain heads is a repercussion", got == "repercussion", got)

    print("\nwhich glyphs carry the ribbon")
    for contour, expected in (("du", True), ("dud", True), ("dudu", True),
                              ("duu", True), ("d", False), ("u", False),
                              ("ud", False), ("dd", False), ("ddu", False)):
        check(f"contour {contour!r} ribbon={expected}",
              figures.has_ribbon(contour) == expected)

    print("\ngrouping into glyphs")
    spacing = 30.0
    tight = figures.group_notes(line_of("hgh", spacing, gap=0.4), spacing)
    check("three close notes are one glyph", len(tight) == 1,
          f"{len(tight)} group(s)")
    wide = figures.group_notes(line_of("hgh", spacing, gap=1.4), spacing)
    check("three well-separated notes are three glyphs", len(wide) == 3,
          f"{len(wide)} group(s)")

    # The direction asymmetry: a ribbon's two ends descend and sit far
    # apart, so a descending pair gets a wider join than an ascending one.
    # Without this a porrectus is always split; with a single wide
    # threshold instead, neighbouring podatus figures merge.
    mid = 0.5 * (figures.GLYPH_GAP_RATIO + figures.DESCENDING_GAP_RATIO)
    falling = [FakeNote(60.0, 40.0, "h"), FakeNote(60.0 + mid * spacing, 90.0, "g")]
    rising = [FakeNote(60.0, 90.0, "g"), FakeNote(60.0 + mid * spacing, 40.0, "h")]
    check("a descending pair at a mid gap is one glyph",
          len(figures.group_notes(falling, spacing)) == 1,
          f"gap {mid:.2f} spacings")
    check("an ascending pair at the same gap is two glyphs",
          len(figures.group_notes(rising, spacing)) == 2,
          f"gap {mid:.2f} spacings")
    check("the descending threshold really is the wider one",
          figures.DESCENDING_GAP_RATIO > figures.GLYPH_GAP_RATIO,
          f"{figures.DESCENDING_GAP_RATIO} vs {figures.GLYPH_GAP_RATIO}")
    stacked = [FakeNote(100.0, 60.0, "g"), FakeNote(100.0, 30.0, "h")]
    groups = figures.group_notes(stacked, spacing)
    check("a stacked pair is one glyph", len(groups) == 1, f"{len(groups)}")
    check("a stacked pair reads bottom to top",
          [n.position for n in groups[0]] == ["g", "h"],
          "".join(n.position for n in groups[0]))
    check("a stacked pair is a podatus",
          figures.name_for(groups[0])[0] == "podatus")

    print("\nribbon trace")
    ink, (bx, by), (tx, ty) = synthetic_swoosh()
    found = figures.trace_swoosh(ink, bx, by, 30.0)
    check("finds a synthetic swoosh", found is not None)
    if found:
        check("locates its top-left end",
              abs(found["x"] - tx) < 0.9 * 30 and abs(found["y"] - ty) < 0.9 * 30,
              f"found ({found['x']:.0f},{found['y']:.0f}), drawn at ({tx},{ty})")
        check("reports a climb", found["climb"] >= 0.40,
              f"{found['climb']:.2f} spacings")
    square_ink, (sx, sy) = synthetic_square()
    check("rejects a plain square head",
          figures.trace_swoosh(square_ink, sx, sy, 30.0) is None)

    print("\nevery nameable figure is documented")
    db = json.loads(NEUMES.read_text(encoding="utf-8"))
    catalogued = {n.get("name") for n in db.get("neumes", [])}
    nameable = set(figures.CONTOURS.values()) | {
        "salicus", "repercussion", "compound neume"
    }
    missing = sorted(nameable - catalogued)
    check("no nameable figure is missing from neumes.json", not missing,
          ", ".join(missing) or "all present")

    porrectus = next((n for n in db["neumes"] if n.get("name") == "porrectus"), None)
    check("the porrectus documents how its ribbon is drawn",
          bool(porrectus and porrectus.get("detect", {}).get("ribbon")))
    check("the porrectus records that its first note has no head",
          bool(porrectus
               and "NO square" in porrectus.get("detect", {}).get("first_note", "")))

    print("\nreading order survives the merge with bar lines")
    # StaffReading.elements() used to re-sort notes by x. Two stacked
    # heads differ by a fraction of a pixel in x, so that silently
    # returned them top-first and every podatus came out backwards -
    # measured, the largest single cause of syllables carrying the wrong
    # notes, worth 3.5 points of pitch accuracy on its own.
    reading = staffread.StaffReading(index=0, clef="c4", clef_confidence=1.0)
    # A podatus: lower head first, upper head a hair further right.
    reading.notes = [
        staffread.ReadNote(x=100.0, y=120.0, position="g"),
        staffread.ReadNote(x=100.4, y=90.0, position="i"),
    ]
    reading.bars = [staffread.ReadBar(x=200.0, kind=",")]
    order = [e for e in reading.elements()
             if isinstance(e, staffread.ReadNote)]
    check("a stacked pair still reads bottom to top",
          [n.position for n in order] == ["g", "i"],
          "".join(n.position for n in order))
    check("the bar still lands after both notes",
          isinstance(reading.elements()[-1], staffread.ReadBar))

    # And a bar BEFORE the notes must still come first.
    reading.bars = [staffread.ReadBar(x=10.0, kind=",")]
    check("a bar before the notes comes first",
          isinstance(reading.elements()[0], staffread.ReadBar))

    print("\nalignment constants are scale-free")
    # Every geometric rule must be a fraction of staff spacing, never a
    # pixel count: a bare constant means one thing on a 34-pixel staff
    # and another on a 60-pixel scan. `align` carried a hard-coded 14
    # pixels for exactly this and it was worth half a point once fitted.
    from pipeline import lyrics as lyrics_mod

    check("the syllable reach is a ratio, not a pixel count",
          0.0 < lyrics_mod.SYLLABLE_REACH_RATIO < 2.0,
          str(lyrics_mod.SYLLABLE_REACH_RATIO))

    class _Syl:
        def __init__(self, text, x0, x1):
            self.text, self.x0, self.x1 = text, x0, x1
            self.y, self.word_final = 0.0, True

    class _Reading:
        def __init__(self, notes):
            self._notes = notes
        def elements(self):
            return self._notes

    # A note just left of a syllable belongs to it; the reach scales, so
    # doubling the staff size must not change which syllable owns it.
    for spacing in (34.0, 68.0):
        offset = 0.15 * spacing
        note = staffread.ReadNote(x=200.0 - offset, y=0.0, position="g")
        pairs = lyrics_mod.align(_Reading([note]),
                                 [_Syl("a", 200.0, 260.0)], spacing)
        owned = [s for s, els in pairs if s is not None and els]
        check(f"at spacing {spacing:.0f} the near note is owned",
              len(owned) == 1, f"{len(owned)} owner(s)")

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"figure recognition verified — {len(nameable)} figures nameable, "
          f"all documented")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

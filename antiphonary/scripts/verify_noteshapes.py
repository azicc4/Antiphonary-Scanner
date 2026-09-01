"""Verify the note-kind classifier: its library, its claims, and its output.

The classifier decides what KIND each head is — square, diamond, quilisma,
oriscus, and whether a stem makes it a virga. Three things can rot quietly
here, so each is checked:

  1. The exemplar library loads and matches the shape its metadata claims.
     A sprite sheet read at the wrong stride yields garbage correlations
     rather than an error.

  2. Every shipped kind still scores above the floor it was shipped for. A
     kind that cannot identify itself still competes for every other kind's
     heads, so a silent regression costs accuracy everywhere, not just on
     that kind.

  3. The vocabulary agrees end to end: what the classifier can report, what
     ReadNote writes as GABC, and what the character database documents.
     If these drift, the viewer's click-to-identify panel describes one
     thing while the export writes another.

Usage:
    python scripts/verify_noteshapes.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pipeline import gabc, noteshapes, staffread  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NEUMES = PROJECT_ROOT / "pipeline" / "data" / "neumes.json"

# The floor build_note_templates.py enforces when deciding what to ship.
MIN_F1 = 0.50

# Kind name -> the shapes key documenting it in the character database.
DOCUMENTED_AS = {
    "punctum": "punctum",
    "inclinatum": "punctum_inclinatum",
    "quilisma": "quilisma",
    "oriscus": "oriscus",
    "stropha": "stropha",
    "cavum": "punctum_cavum",
    "liquescent": "liquescent_deminutus",
    "virga": "virga",
}


def main() -> int:
    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    print("exemplar library")
    ok = noteshapes.available()
    check("library present and loadable", ok,
          noteshapes.TEMPLATE_IMAGE.name if ok else "run scripts/build_note_templates.py")
    if not ok:
        print("\nnothing further can be checked without a library")
        return 1

    meta = json.loads(noteshapes.TEMPLATE_META.read_text(encoding="utf-8"))
    library = noteshapes._load()

    head_w, head_h = meta["head_size"]
    stem_w, stem_h = meta["stem_size"]
    check("head window matches the metadata",
          head_w == round(sum(noteshapes.HEAD_WINDOW[:2]) * noteshapes.REF_SPACING)
          and head_h == round(sum(noteshapes.HEAD_WINDOW[2:]) * noteshapes.REF_SPACING),
          f"{head_w}x{head_h}")
    check("stem window matches the metadata",
          stem_w == round(sum(noteshapes.STEM_WINDOW[:2]) * noteshapes.REF_SPACING)
          and stem_h == round(sum(noteshapes.STEM_WINDOW[2:]) * noteshapes.REF_SPACING),
          f"{stem_w}x{stem_h}")

    for kind, block in meta["head"].items():
        vectors = library["head"].get(kind)
        check(f"{kind}: exemplars loaded", vectors is not None
              and len(vectors) == block["count"],
              f"{0 if vectors is None else len(vectors)}/{block['count']}")

    # Every exemplar must be a unit vector: that is what makes a dot product
    # a correlation. A zero-length row means a blank patch was stored.
    for group in ("head", "stem"):
        bad = [
            k for k, v in library[group].items()
            if len(v) and not np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)
        ]
        check(f"{group} exemplars are normalised", not bad, ", ".join(bad))

    print("\nmeasured quality (leave-one-chant-out, recorded at build time)")
    measured = meta.get("measured", {})
    check("build recorded its scoring", bool(measured),
          f"{len(measured)} kinds scored")
    for kind in meta["head"]:
        score = measured.get(kind)
        if not score:
            check(f"{kind}: has a recorded score", False)
            continue
        check(f"{kind}: F1 {100*score['f1']:.1f}% >= floor",
              score["f1"] >= MIN_F1,
              f"n={score['n']}, precision {100*score['precision']:.1f}%")
    stem_score = measured.get("virga(stem)")
    if stem_score:
        print(f"  [note] virga (stem) F1 {100*stem_score['f1']:.1f}% "
              f"on {stem_score['n']} examples")

    print("\nvocabulary agrees end to end")
    shipped = set(meta["head"])
    check("every shipped kind is a known shape kind",
          shipped <= set(noteshapes.SHAPE_KINDS),
          ", ".join(sorted(shipped - set(noteshapes.SHAPE_KINDS))) or "yes")

    db = json.loads(NEUMES.read_text(encoding="utf-8"))
    undocumented = [
        k for k in shipped | {"virga"}
        if DOCUMENTED_AS.get(k) not in db.get("shapes", {})
    ]
    check("every shipped kind is documented in neumes.json",
          not undocumented, ", ".join(undocumented) or "yes")

    missing_cue = [
        k for k in shipped | {"virga"}
        if "detect" not in db["shapes"].get(DOCUMENTED_AS.get(k, ""), {})
    ]
    check("every shipped kind documents how it is identified",
          not missing_cue, ", ".join(missing_cue) or "yes")

    # The GABC a kind writes must parse back to that same kind — otherwise
    # the export says something different from the panel.
    print("\nGABC round-trip: kind -> notation -> kind")
    for kind, suffix in (("punctum", ""), ("quilisma", "w"), ("oriscus", "o"),
                         ("stropha", "s"), ("cavum", "r")):
        note = staffread.ReadNote(x=0, y=0, position="g", shape=kind)
        written = note.gabc_letter()
        parsed = [e for e in gabc.parse_notation(written)
                  if isinstance(e, gabc.Note)]
        attr = {"quilisma": "quilisma", "oriscus": "oriscus",
                "stropha": "stropha", "cavum": "cavum"}.get(kind)
        ok = len(parsed) == 1 and parsed[0].pitch == "g"
        if ok and attr:
            ok = bool(getattr(parsed[0], attr))
        check(f"{kind} writes {written!r}", ok, f"suffix {suffix!r}")

    virga = staffread.ReadNote(x=0, y=0, position="g", shape="punctum", stem=True)
    parsed = [e for e in gabc.parse_notation(virga.gabc_letter())
              if isinstance(e, gabc.Note)]
    check("virga writes 'gv'",
          virga.gabc_letter() == "gv" and len(parsed) == 1 and parsed[0].virga,
          f"kind reported as {virga.kind!r}")

    inclinatum = staffread.ReadNote(x=0, y=0, position="g", shape="inclinatum")
    parsed = [e for e in gabc.parse_notation(inclinatum.gabc_letter())
              if isinstance(e, gabc.Note)]
    check("inclinatum writes 'G' (case, not suffix)",
          inclinatum.gabc_letter() == "G"
          and len(parsed) == 1 and parsed[0].inclinatum)

    # A stem is only meaningful on a square. A diamond with a tail is a
    # misread, and gabc_letter must not silently write one.
    diamond = staffread.ReadNote(x=0, y=0, position="g",
                                 shape="inclinatum", stem=True)
    check("a stemmed diamond does not write a virga suffix",
          diamond.gabc_letter() == "G", diamond.gabc_letter())

    print("\nhollow heads (punctum cavum)")
    # A cavum is outlined, not filled, so solid-box matching cannot see
    # it: TM_CCORR_NORMED scores how much of the window is ink. It is
    # found by the hole it encloses instead - which is why it is DETECTED
    # structurally rather than classified, the classifier having too few
    # examples to ship its kind.
    from pipeline import notes as notes_mod

    spacing = 34
    canvas = np.zeros((int(4 * spacing), int(6 * spacing)), np.uint8)
    cx, cy = int(3 * spacing), int(2 * spacing)
    hw, hh = int(0.27 * spacing), int(0.33 * spacing)
    cv2.rectangle(canvas, (cx - hw, cy - hh), (cx + hw, cy + hh), 1, 2)

    class _Staff:
        def __init__(self, spacing):
            self.spacing = spacing
            self.line_y = [cy - 1.5 * spacing + i * spacing for i in range(4)]

    staff = _Staff(spacing)
    holes = notes_mod.detect_hollow_heads(canvas, staff, 0)
    check("an outlined head is found", len(holes) == 1, f"{len(holes)} found")
    if holes:
        check("its centre is located",
              abs(holes[0][0] - cx) < 0.3 * spacing
              and abs(holes[0][1] - cy) < 0.3 * spacing,
              f"({holes[0][0]:.0f},{holes[0][1]:.0f}) vs ({cx},{cy})")

    filled = np.zeros_like(canvas)
    cv2.rectangle(filled, (cx - hw, cy - hh), (cx + hw, cy + hh), 1, -1)
    check("a filled head is NOT reported hollow",
          not notes_mod.detect_hollow_heads(filled, staff, 0))
    check("the fill ceiling leaves room for an outline",
          0.0 < notes_mod.HOLLOW_FILL_MAX < 1.0,
          str(notes_mod.HOLLOW_FILL_MAX))
    # Measured over the corpus: of 713 cavum notes the highest sits on `k`.
    check("positions above `k` are refused",
          set(notes_mod.HOLLOW_FORBIDDEN_POSITIONS) == {"l", "m"},
          "".join(sorted(notes_mod.HOLLOW_FORBIDDEN_POSITIONS)))

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"note-kind classifier verified — {len(shipped)} kinds shipped: "
          f"{', '.join(sorted(shipped))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

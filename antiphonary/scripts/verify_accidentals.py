"""Verify accidental reading, and the safety rule that governs it.

The dangerous failure here is not a missed sign but an invented one: a
false flat silently transposes every following note on its position until
the next bar, and nothing in the output looks wrong. So the checks are
mostly about the auto-apply boundary rather than about detection.

  1. The library loads and every shipped kind knows its own threshold and
     measured quality.
  2. Only kinds whose fitted precision justifies it may be auto-applied.
     A suggestion must never reach the GABC or remove a note - applying
     the flat at its best-F1 threshold marked 35 signs on a page holding
     three and deleted half the notes.
  3. GABC round-trips: a sign written by the engine parses back to the
     same accidental on the same position.
  4. Position mapping is exact both ways, since a sign's own letter is
     what says which line it stands on.

Usage:
    python scripts/verify_accidentals.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from pipeline import accidentals as acc  # noqa: E402
from pipeline import gabc  # noqa: E402
from pipeline import notes as notes_mod  # noqa: E402


class FakeStaff:
    def __init__(self, spacing=34.0, top=40.0):
        self.spacing = spacing
        self.line_y = [top + i * spacing for i in range(4)]


def main() -> int:
    failures: list[str] = []

    def check(label, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    print("library")
    check("template metadata present", acc.TEMPLATE_META.exists(),
          acc.TEMPLATE_META.name)
    if not acc.TEMPLATE_META.exists():
        print("\nrun scripts/build_accidental_templates.py first")
        return 1

    meta = json.loads(acc.TEMPLATE_META.read_text(encoding="utf-8"))
    shipped = meta.get("kinds", {})
    check("at least one kind is shipped", bool(shipped),
          ", ".join(sorted(shipped)) or "none")
    check("library loads", acc.available(), ", ".join(acc.kinds()))

    for kind, entry in shipped.items():
        check(f"{kind}: has exemplars and a size",
              entry.get("examples", 0) > 0 and len(entry.get("size", [])) == 2,
              f"{entry.get('examples')} exemplar(s) at {entry.get('size')}")
        check(f"{kind}: threshold recorded",
              isinstance(entry.get("threshold"), (int, float)),
              str(entry.get("threshold")))
        check(f"{kind}: measured quality recorded", "measured" in entry,
              json.dumps(entry.get("measured", {})))

    print("\nthe auto-apply boundary")
    auto = acc.auto_kinds()
    check("auto_kinds only names shipped kinds", auto <= set(shipped),
          ", ".join(sorted(auto)) or "none")
    for kind, entry in shipped.items():
        measured = entry.get("measured", {})
        precision = measured.get("precision", 0.0)
        if entry.get("auto_apply"):
            check(f"{kind}: auto-applied, so precision must justify it",
                  precision >= 0.60, f"precision {precision:.2f}")
        else:
            check(f"{kind}: suggestion only, so it must not be auto",
                  kind not in auto, f"precision {precision:.2f}")

    # A suggestion must not be able to remove a note.
    class Sign:
        def __init__(self, kind, x, y):
            self.kind, self.x, self.y = kind, x, y

    class Head:
        def __init__(self, x, y):
            self.x, self.y = x, y

    suggestion_kinds = [k for k in shipped if k not in auto]
    if suggestion_kinds:
        head = Head(100.0, 100.0)
        taken = acc.claimed_note_xs(
            [s for s in [Sign(suggestion_kinds[0], 100.0, 100.0)]
             if acc.is_auto(s)],
            [head], 34.0,
        )
        check("a suggestion claims no note", not taken)
    if auto:
        head = Head(100.0, 100.0)
        taken = acc.claimed_note_xs(
            [Sign(sorted(auto)[0], 100.0, 100.0)], [head], 34.0
        )
        check("an auto-applied sign claims the head it sits on", len(taken) == 1)

    print("\nGABC round-trip")
    for kind, suffix in sorted(acc.SUFFIX.items()):
        sign = acc.Accidental(kind=kind, x=0, y=0, position="i", score=1.0)
        written = sign.gabc
        parsed = [e for e in gabc.parse_notation(written)
                  if isinstance(e, gabc.Note)]
        ok = (len(parsed) == 1 and parsed[0].pitch == "i"
              and parsed[0].accidental == suffix)
        check(f"{kind} writes {written!r} and parses back", ok,
              f"suffix {suffix!r}")

    print("\nstaff position mapping")
    staff = FakeStaff()
    bad = []
    for position in notes_mod.LADDER:
        y = notes_mod.y_for_position(position, staff.line_y, staff.spacing)
        back, _ = notes_mod._position_for(y, staff.line_y, staff.spacing)
        if back != position:
            bad.append(position)
    check("every position round-trips through y", not bad, ",".join(bad) or "all")
    check("the bottom line is 'd'",
          notes_mod._position_for(staff.line_y[3], staff.line_y,
                                  staff.spacing)[0] == "d")

    print("\ncontext rule")
    signs = [acc.Accidental(kind="flat", x=100.0, y=100.0, position="i", score=1)]
    check("a sign with a note to its right is kept",
          len(acc.keep_in_context(signs, [Head(130.0, 100.0)], 34.0)) == 1)
    check("a sign with nothing after it is dropped",
          len(acc.keep_in_context(signs, [Head(40.0, 100.0)], 34.0)) == 0)

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"accidentals verified — shipped: {', '.join(sorted(shipped))}; "
          f"auto-applied: {', '.join(sorted(auto)) or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

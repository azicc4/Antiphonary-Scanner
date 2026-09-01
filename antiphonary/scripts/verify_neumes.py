"""Verify that every GABC character and every neume form is handled.

Sources:
    https://gregorio-project.github.io/gabc/details.html   (character reference)
    https://gregorio-project.github.io/structure.html      (neume structure)

Two separate things are checked, because they fail differently:

  1. Every *character* in the reference parses to the right property. A
     modifier the parser does not know breaks out of its scan loop, and the
     rest of that neume is silently dropped — a wrong transcription that
     raises nothing.

  2. Every *neume form* yields the right pitches in the right order. Neumes
     are not written by name in GABC; they emerge from the letters. The value
     of listing them is confirming that each printed shape maps to a sequence
     we actually produce.

Usage:
    python scripts/verify_neumes.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import gabc  # noqa: E402


def notes_of(notation: str) -> list[gabc.Note]:
    return [e for e in gabc.parse_notation(notation) if isinstance(e, gabc.Note)]


# (label, notation, attribute expected True on the first note)
MODIFIERS = [
    ("punctum quadratum",      "g",   None),
    ("punctum inclinatum",     "G",   "inclinatum"),
    ("virga right",            "gv",  "virga"),
    ("virga left",             "gV",  "virga"),
    ("quilisma",               "gw",  "quilisma"),
    ("oriscus",                "go",  "oriscus"),
    ("oriscus down",           "go0", "oriscus"),
    ("oriscus up",             "go1", "oriscus"),
    ("stropha",                "gs",  "stropha"),
    ("pes quadratus",          "gq",  "quadratus"),
    ("punctum cavum",          "gr",  "cavum"),
    ("linea punctum",          "gR",  "linea"),
    ("liquescent deminutus",   "g~",  None),
    ("liquescent ascending",   "g<",  None),
    ("liquescent descending",  "g>",  None),
    ("mora dot",               "g.",  None),
    ("horizontal episema",     "g_",  "episema_h"),
    ("episema forced below",   "g_0", "episema_h"),
    ("episema forced above",   "g_1", "episema_h"),
    ("short episema",          "g_3", "episema_h"),
    ("vertical episema",       "g'",  "episema_v"),
    ("ictus forced below",     "g'0", "episema_v"),
    ("initio debilis",         "-g",  "initio_debilis"),
    ("inclinatum descending",  "G0",  "inclinatum"),
    ("inclinatum ascending",   "G1",  "inclinatum"),
    ("inclinatum unison",      "G2",  "inclinatum"),
]

# Neume forms. (name, notation, expected pitch sequence)
NEUMES = [
    ("punctum",              "g",      ["g"]),
    ("virga",                "gv",     ["g"]),
    ("podatus / pes",        "gh",     ["g", "h"]),
    ("clivis",               "hg",     ["h", "g"]),
    ("torculus",             "ghg",    ["g", "h", "g"]),
    ("porrectus",            "hgh",    ["h", "g", "h"]),
    ("climacus",             "hGF",    ["h", "g", "f"]),
    ("scandicus",            "fgh",    ["f", "g", "h"]),
    ("salicus",              "fgoh",   ["f", "g", "h"]),
    ("distropha / bistropha", "gsgs",  ["g", "g"]),
    ("tristropha",           "gsgsgs", ["g", "g", "g"]),
    ("pressus",              "ghog",   ["g", "h", "g"]),
    ("quilisma group",       "fgwh",   ["f", "g", "h"]),
    ("scandicus flexus",     "fghg",   ["f", "g", "h", "g"]),
    ("porrectus flexus",     "hghg",   ["h", "g", "h", "g"]),
]

ACCIDENTALS = [("flat", "gx", "x"), ("natural", "gy", "y"), ("sharp", "g#", "#")]

# The full Solesmes bar chart: , ' ; : :? :: ;1..;6 :' ,_ ,0
BARS = [(",", ","), ("'", "'"), (";", ";"), (":", ":"), (":?", ":?"),
        ("::", "::"), (";1", ";"), (";2", ";"), (";3", ";"), (";4", ";"),
        (";5", ";"), (";6", ";"), (":'", ":'"), (",_", ","), (",0", ",")]

# Things that must produce no sung note at all.
NON_NOTES = [
    ("line break",        "z"),
    ("line break no just", "Z"),
    ("custos inside line", "z0"),
    ("manual custos",     "g+"),
    ("neumatic cut",      "/"),
    ("large cut",         "//"),
    ("no space",          "!"),
    ("fusion",            "@"),
    ("choral sign",       "[cs:t]"),
    ("brace",             "[ob:1;6mm]"),
    ("manual offset",     "[oh:h]"),
]

CLEFS = [("c1", "c", 1, False), ("c2", "c", 2, False), ("c3", "c", 3, False),
         ("c4", "c", 4, False), ("f1", "f", 1, False), ("f3", "f", 3, False),
         ("cb3", "c", 3, True), ("cb4", "c", 4, True)]


def check_database(check) -> None:
    """The neume catalogue must stay parseable and in step with the parser.

    pipeline/data/neumes.json is the project's reference for what each
    printed form is and how it is written. If an entry's GABC no longer
    parses to the note count it claims, the catalogue and the code have
    drifted apart — and the catalogue is what the vision prompt quotes.
    """
    import json

    path = Path(__file__).resolve().parent.parent / "pipeline" / "data" / "neumes.json"
    check("neume database present", path.exists(), str(path.name))
    if not path.exists():
        return

    data = json.loads(path.read_text(encoding="utf-8"))
    check("database has neume entries", len(data.get("neumes", [])) >= 15,
          f"{len(data.get('neumes', []))} entries")
    check("database has shape entries", len(data.get("shapes", {})) >= 10,
          f"{len(data.get('shapes', {}))} shapes")

    mismatched: list[str] = []
    for entry in data.get("neumes", []):
        notation = entry.get("gabc", "").strip("()")
        if not notation:
            continue
        parsed = [
            e for e in gabc.parse_notation(notation) if isinstance(e, gabc.Note)
        ]
        expected = entry.get("notes")
        if isinstance(expected, int) and len(parsed) != expected:
            mismatched.append(f"{entry['name']}: says {expected}, parses {len(parsed)}")
    check("every catalogued neume parses to its stated note count",
          not mismatched, "; ".join(mismatched[:3]) if mismatched else "")

    for shape_name, shape in data.get("shapes", {}).items():
        notation = shape.get("gabc", "").lstrip("-")
        if notation and not [
            e for e in gabc.parse_notation(shape["gabc"])
            if isinstance(e, gabc.Note)
        ]:
            mismatched.append(shape_name)
    check("every catalogued shape yields a note", not mismatched,
          ", ".join(mismatched[:3]) if mismatched else "")


def main() -> int:
    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    print("single-note modifiers")
    for label, notation, attribute in MODIFIERS:
        parsed = notes_of(notation)
        ok = len(parsed) == 1 and parsed[0].pitch == "g"
        if ok and attribute:
            ok = bool(getattr(parsed[0], attribute))
        check(label, ok, f"{notation!r} -> {[str(n) for n in parsed]}")

    print("\nliquescents carry their direction")
    for notation, expected in (("g~", "~"), ("g<", "<"), ("g>", ">")):
        parsed = notes_of(notation)
        check(f"liquescent {expected}",
              len(parsed) == 1 and parsed[0].liquescent == expected,
              f"{notation!r} -> {parsed[0].liquescent!r}" if parsed else "no note")

    print("\nmora dots count")
    for notation, expected in (("g.", 1), ("g..", 2)):
        parsed = notes_of(notation)
        check(f"{expected} dot(s)", len(parsed) == 1 and parsed[0].mora == expected,
              f"{notation!r} -> mora={parsed[0].mora}" if parsed else "no note")

    print("\naccidentals")
    for label, notation, expected in ACCIDENTALS:
        parsed = notes_of(notation)
        check(label, len(parsed) == 1 and parsed[0].accidental == expected,
              f"{notation!r} -> {parsed[0].accidental!r}" if parsed else "no note")

    print("\nneume forms (pitch sequence and order)")
    for name, notation, expected in NEUMES:
        parsed = [n.pitch for n in notes_of(notation)]
        check(name, parsed == expected, f"{notation!r} -> {''.join(parsed)}")

    print("\nbar lines")
    for notation, expected in BARS:
        elements = gabc.parse_notation(notation)
        divisios = [e for e in elements if isinstance(e, gabc.Divisio)]
        check(f"bar {notation!r}",
              len(divisios) == 1 and divisios[0].kind.rstrip("0123456789") == expected,
              f"-> {[str(d) for d in divisios]}")

    print("\nclefs")
    for notation, kind, line, flat in CLEFS:
        elements = gabc.parse_notation(notation)
        clefs = [e for e in elements if isinstance(e, gabc.Clef)]
        ok = (len(clefs) == 1 and clefs[0].kind == kind
              and clefs[0].line == line and clefs[0].flat == flat)
        check(f"clef {notation}", ok, f"-> {[str(c) for c in clefs]}")

    print("\nnon-notes produce no note")
    for label, notation in NON_NOTES:
        parsed = notes_of(notation)
        check(label, not parsed, f"{notation!r} -> {[str(n) for n in parsed]}")

    print("\nneume database (pipeline/data/neumes.json)")
    check_database(check)

    print("\nround-trip stability")
    for name, notation, _ in NEUMES:
        rendered = "".join(str(e) for e in gabc.parse_notation(notation))
        again = "".join(str(e) for e in gabc.parse_notation(rendered))
        check(f"{name} round-trips", rendered == again, f"{rendered!r} vs {again!r}")

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for name in failures:
            print(f"  - {name}")
        return 1
    print("every documented character and neume form is handled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

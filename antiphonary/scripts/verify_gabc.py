"""Verify the GABC parser, normaliser and comparator against the real corpus.

Three properties matter, and all three are checked against every AR chant we
have rather than a handful of hand-picked cases:

  1. Self-comparison is perfect. A chant compared to itself must score 100%,
     or every accuracy number downstream is meaningless.
  2. Normalisation is idempotent. Normalising twice must equal normalising
     once, or the canonical form is not canonical.
  3. Layout noise is invisible. Injecting spacing hints, manual offsets and
     TeX passthrough must not change the comparison — that is the whole point
     of the "extraneous characters" handling.

Usage:
    python scripts/verify_gabc.py
"""

from __future__ import annotations

import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import store  # noqa: E402
from pipeline import gabc  # noqa: E402


def main() -> int:
    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    with store.session() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT c.id, c.incipit, c.gabc
            FROM gregobase_page_index i JOIN gregobase_chants c ON c.id = i.chant_id
            WHERE i.source IN (6, 53) AND c.gabc IS NOT NULL AND c.gabc != ''
            """
        ).fetchall()

    print(f"corpus: {len(rows)} Antiphonale Romanum chants\n")

    print("parsing")
    parsed = 0
    no_notes: list[int] = []
    for row in rows:
        score = gabc.parse(row["gabc"])
        parsed += 1
        if not score.notes:
            no_notes.append(row["id"])
    check("every chant parses", parsed == len(rows), f"{parsed}/{len(rows)}")
    check("every chant yields notes", not no_notes,
          f"{len(no_notes)} without notes" if no_notes else "")

    clefs = sum(1 for r in rows if gabc.parse(r["gabc"]).clef is not None)
    check("clef detected", clefs > 0.95 * len(rows), f"{clefs}/{len(rows)}")

    print("\nself-comparison (a chant must equal itself)")
    imperfect: list[str] = []
    for row in rows:
        result = gabc.compare(row["gabc"], row["gabc"], level="full")
        if not result.exact or result.accuracy < 1.0:
            imperfect.append(f"{row['id']} {row['incipit']!r} -> {result.summary()}")
    check("all chants self-compare at 100%", not imperfect,
          f"{len(imperfect)} imperfect" if imperfect else f"{len(rows)} chants")
    for line in imperfect[:5]:
        print(f"      {line}")

    print("\nnormalisation is idempotent")
    unstable: list[str] = []
    for row in rows:
        once = gabc.normalize(row["gabc"])
        twice = gabc.normalize(once)
        if once != twice:
            unstable.append(f"{row['id']} {row['incipit']!r}")
    check("normalize(normalize(x)) == normalize(x)", not unstable,
          f"{len(unstable)} unstable" if unstable else f"{len(rows)} chants")
    for line in unstable[:5]:
        print(f"      {line}")

    print("\nlayout noise is ignored")
    noise_cases = [
        ("neume grouping", lambda g: g.replace(")", "!)", 1) if ")" in g else g),
        ("spacing slash", lambda g: g.replace(")", "/)", 1) if ")" in g else g),
        ("manual offset", lambda g: g.replace(")", "[oh:h])", 1) if ")" in g else g),
        ("tex passthrough", lambda g: "<v>\\hspace{2mm}</v>" + g),
        ("line break hint", lambda g: g.replace(")", "z)", 1) if ")" in g else g),
        ("carriage returns", lambda g: g.replace(" ", " \r\n", 1)),
        ("choral brace", lambda g: g.replace(")", "{ia})", 1) if ")" in g else g),
    ]
    sample = random.Random(20260728).sample(rows, min(120, len(rows)))
    for label, mutate in noise_cases:
        broken = 0
        for row in sample:
            noisy = mutate(row["gabc"])
            result = gabc.compare(row["gabc"], noisy, level="full")
            if not result.exact:
                broken += 1
        check(f"{label} ignored", broken == 0,
              f"{broken}/{len(sample)} affected" if broken else f"{len(sample)} chants")

    print("\nreal differences are still caught")
    # Mutate the parsed structure and re-render, rather than string-replacing
    # in the source: a bare pitch letter also occurs in the lyrics, so a naive
    # replace can silently edit a word instead of a note and prove nothing.
    detected = checked = 0
    for row in sample[:60]:
        score = gabc.parse(row["gabc"])
        if len(score.notes) < 6:
            continue
        checked += 1
        target = score.notes[3]
        replacement = replace(target, pitch="a" if target.pitch != "a" else "b")
        for syl in score.syllables:
            score_elements = syl.elements
            for k, element in enumerate(score_elements):
                if element is target:
                    score_elements[k] = replacement
        if gabc.compare(row["gabc"], gabc.to_gabc(score), level="pitch").differences:
            detected += 1
    check("a wrong pitch is detected", checked > 0 and detected == checked,
          f"{detected}/{checked}")

    print("\ncomparison levels")
    # Needs a chant whose mora dots are in the *notation*; most dots in the
    # corpus are sentence punctuation in the lyrics, which never rendered as
    # rhythm in the first place.
    row = next(
        r for r in rows if any(n.mora for n in gabc.parse(r["gabc"]).notes)
    )
    score = gabc.parse(row["gabc"])
    for syl in score.syllables:
        syl.elements = [
            replace(e, mora=0) if isinstance(e, gabc.Note) and e.mora else e
            for e in syl.elements
        ]
    demoraed = gabc.to_gabc(score)
    pitch_level = gabc.compare(row["gabc"], demoraed, level="pitch")
    full_level = gabc.compare(row["gabc"], demoraed, level="full")
    check("dropping mora dots is invisible at pitch level", pitch_level.exact,
          pitch_level.summary())
    check("dropping mora dots is caught at full level", not full_level.exact,
          full_level.summary())

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {', '.join(failures)}")
        return 1
    print("all GABC checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

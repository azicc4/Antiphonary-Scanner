"""Split the alignment loss into the two failures that need different fixes.

The headline says 73% of gold syllables carry the right notes. That number
alone cannot be acted on, because two very different faults produce it:

  BOUNDARY   we read the right notes but hung them on the wrong syllable.
             The run of notes across a stretch of syllables matches gold
             exactly; only the division differs. Nothing is wrong with the
             note reading - the fix is in how notes are shared out.

  CONTENT    the notes themselves disagree with gold. A head was missed,
             invented, or read at the wrong height. The fix is in detection.

  MISSING    gold has a syllable we never produced, so there is nothing to
             compare. Almost always the OCR did not read the word.

Telling them apart matters because they point at opposite ends of the
pipeline, and the ratio between them decides what is worth working on. Per
note the reading is 97.8% correct; if syllables were only failing because
notes were misread, syllable accuracy would sit near 95%. Whatever the gap
below that is, it is boundary error.

A stretch is judged BOUNDARY when a maximal run of disagreeing syllables
has the same note letters, in the same order, on both sides once the
syllable divisions are removed. That is exactly the claim "same notes,
divided differently".

Usage:
    python scripts/diagnose_alignment.py
    python scripts/diagnose_alignment.py --samples work/samples/corpus --limit 40
    python scripts/diagnose_alignment.py --show 15
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from pipeline import lyrics as lyrics_mod  # noqa: E402
from pipeline import preprocess, staffread  # noqa: E402
from evaluate_alignment import notes_only, units  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = PROJECT_ROOT / "work" / "samples" / "eval"


# In GABC every staff position is one of a-m, in either case. Every other
# letter in a notation group is an ornament rather than a position: `w` is
# a quilisma, `o` an oriscus, `s` a stropha, `r` a cavum, `v` a virga's
# stem, `x` a flat and `y` a natural. Splitting on that boundary separates
# "we put the note in the wrong place" from "we put it in the right place
# but did not see what shape it was" - two faults with two different fixes.
POSITIONS = set("abcdefghijklm") | set("ABCDEFGHIJKLM")


def pitches_only(notation: str) -> str:
    """Just the staff positions, with every ornament letter dropped."""
    return "".join(c for c in notes_only(notation) if c in POSITIONS)


def read_draft(image: Path) -> str:
    words = lyrics_mod.read_words(image) if lyrics_mod.available() else []
    readings, _ = staffread.read_page(image)
    gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    binary = preprocess.sauvola_threshold(gray)
    staves, _ = preprocess.detect_staves(binary)
    if not words:
        return staffread.to_gabc_draft(readings)
    return lyrics_mod.gabc_with_lyrics(readings, words, staves,
                                       binary=binary, image_path=image)


def classify(gold: Sequence[tuple[str, str]],
             found: Sequence[tuple[str, str]]) -> tuple[Counter, list]:
    """Count gold syllables by outcome, and collect the failing stretches.

    The first version of this got the answer wrong, in a way worth keeping
    a note about. It judged a stretch as boundary error only when the text
    alignment itself disagreed. But the commonest distribution fault leaves
    the text perfectly aligned and moves the NOTES: chant 4396 reads
    `mi() nus(geg)` where gold has `mi(g) nus(eg)` - the g belonging to
    "mi" was handed to "nus". Both syllables match on text, so both were
    scored as content failures, and the note reading took the blame for
    what is really a placement fault. That inflated content from a third of
    the loss to two thirds of it.

    So the run is built first and the opcodes only feed it. Consecutive
    failing syllables are merged whatever the alignment said about them,
    and the merged run is asked one question: laid end to end, are these
    the same notes? If they are, every note was read correctly and only the
    division moved.
    """
    matcher = SequenceMatcher(a=[g[0] for g in gold],
                              b=[f[0] for f in found], autojunk=False)

    # Slots in reading order. Each holds the gold syllables and the found
    # syllables the text alignment paired, plus whether the text itself
    # agreed; an equal run gives one slot per syllable, anything else gives
    # one slot for the whole block.
    slots: list[tuple[list, list, bool]] = []
    for tag, g1, g2, f1, f2 in matcher.get_opcodes():
        if tag == "equal":
            slots.extend(([gold[g1 + k]], [found[f1 + k]], True)
                         for k in range(g2 - g1))
        else:
            slots.append((list(gold[g1:g2]), list(found[f1:f2]), False))

    def ok(slot) -> bool:
        """Right notes AND the right word. Both, or the syllable is not
        transcribed - which is what the headline metric counts, so this has
        to agree with it or the two numbers describe different things."""
        gseg, fseg, same_text = slot
        return (same_text and len(gseg) == len(fseg) == 1
                and notes_only(gseg[0][1]) == notes_only(fseg[0][1]))

    tally: Counter = Counter()
    stretches: list = []
    index = 0
    while index < len(slots):
        if ok(slots[index]):
            tally["right"] += 1
            index += 1
            continue
        start = index
        while index < len(slots) and not ok(slots[index]):
            index += 1
        gseg = [u for s in slots[start:index] for u in s[0]]
        fseg = [u for s in slots[start:index] for u in s[1]]
        if not gseg:
            # Syllables we invented out of nothing, with no gold behind
            # them. They are a real fault but not a GOLD syllable, and the
            # tally is what gold_total is summed from - counting them here
            # would inflate the denominator and quietly flatter every
            # percentage below. They show up instead as the notes missing
            # from whichever gold syllable should have had them.
            continue
        gnotes = "".join(notes_only(n) for _, n in gseg)
        fnotes = "".join(notes_only(n) for _, n in fseg)
        if gnotes == fnotes:
            # Same notes either side. One syllable against one means the
            # notes were placed correctly and only the word was misread;
            # more than one means the division moved.
            kind = "text" if len(gseg) == len(fseg) == 1 else "boundary"
        elif not fnotes:
            kind = "missing"
        elif ("".join(pitches_only(n) for _, n in gseg)
              == "".join(pitches_only(n) for _, n in fseg)):
            kind = "ornament"
        else:
            kind = "pitch"
        tally[kind] += len(gseg)
        stretches.append((kind, gseg, fseg))
    return tally, stretches


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--show", type=int, default=10,
                        help="how many failing stretches to print")
    args = parser.parse_args(argv)

    manifest = args.samples.resolve() / "manifest.json"
    if not manifest.exists():
        print(f"no manifest at {manifest}")
        return 1
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if args.limit:
        entries = entries[:args.limit]

    total: Counter = Counter()
    worst: list = []
    for entry in entries:
        image = PROJECT_ROOT / entry["image"]
        gold_path = PROJECT_ROOT / entry["gabc_file"]
        if not (image.exists() and gold_path.exists()):
            continue
        gold = units(gold_path.read_text(encoding="utf-8"))
        if not gold:
            continue
        try:
            draft = read_draft(image)
        except Exception as exc:                        # noqa: BLE001
            print(f"{entry['chant_id']:>7} reading failed: {exc}")
            continue
        tally, stretches = classify(gold, units(draft))
        total.update(tally)
        for kind, gseg, fseg in stretches:
            worst.append((entry["chant_id"], kind, gseg, fseg))

    gold_total = sum(total.values())
    if not gold_total:
        print("nothing measured")
        return 1

    print(f"\n{'=' * 66}")
    print(f"gold syllables : {gold_total}")
    labels = {
        "right": "carries exactly the notes gold gives it",
        "text": "right notes, misread word - an OCR fault, not a note one",
        "boundary": "right notes, wrong syllable - a placement fault",
        "ornament": "right positions, wrong shape - quilisma, flat, virga",
        "pitch": "a note genuinely misread, missed or invented",
        "missing": "no notes at all, usually the word was not read",
    }
    for kind in ("right", "text", "boundary", "ornament", "pitch",
                 "missing"):
        n = total[kind]
        print(f"{kind:>9} : {n:>5}  {100 * n / gold_total:5.1f}%  "
              f"{labels[kind]}")
    print("=" * 66)
    placement = total["boundary"] + total["ornament"]
    print(f"\nreachable without better head detection: "
          f"{100 * placement / gold_total:.1f}% "
          f"(boundary {100 * total['boundary'] / gold_total:.1f}% + "
          f"ornament {100 * total['ornament'] / gold_total:.1f}%)")
    print(f"needs better detection                 : "
          f"{100 * total['pitch'] / gold_total:.1f}%")
    print(f"needs better OCR                       : "
          f"{100 * (total['missing'] + total['text']) / gold_total:.1f}%\n")

    for kind in ("boundary", "ornament", "pitch"):
        shown = [w for w in worst if w[1] == kind][:args.show]
        if not shown:
            continue
        print(f"--- {kind} ---")
        for chant, _, gseg, fseg in shown:
            g = " ".join(f"{t}({notes_only(n)})" for t, n in gseg)
            f = " ".join(f"{t}({notes_only(n)})" for t, n in fseg) or "(nothing)"
            print(f"{chant:>7}  gold  {g}")
            print(f"{'':>7}  ours  {f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

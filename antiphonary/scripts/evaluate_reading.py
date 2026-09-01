"""Measure the full staff reading against the corpus GABC.

evaluate_notes.py scores bare pitch sequences. This scores everything the
reworked engine claims to read, each against the gold transcription:

    clef        exact string (c4, c3, f3...)
    notes       pitch AND shape — a diamond read as a square counts wrong
    order       stacked columns must read bottom-to-top
    bars        the divisio sequence, by base kind

Usage:
    python scripts/evaluate_reading.py
    python scripts/evaluate_reading.py --verbose
"""

from __future__ import annotations

import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import gabc as gabc_mod  # noqa: E402
from pipeline import staffread  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = PROJECT_ROOT / "work" / "samples" / "eval"


def gold_token(note) -> str:
    """One gold note in the same vocabulary ReadNote.gabc_letter emits.

    Both sides must spell a note the same way or the comparison measures
    the spelling rather than the reading. The inclinatum is upper-cased;
    every other special kind is a suffix after the position letter.
    """
    if note.inclinatum:
        return note.pitch.upper()
    for attr, suffix in (("quilisma", "w"), ("oriscus", "o"),
                         ("stropha", "s"), ("cavum", "r"), ("virga", "v")):
        if getattr(note, attr, False):
            return note.pitch + suffix
    return note.pitch


def gold_reading(gabc_text: str) -> dict:
    score = gabc_mod.parse(gabc_text)
    clef = str(score.clef) if score.clef else ""
    notes = [gold_token(n) for n in score.notes]
    bars = [
        e.kind.rstrip("0123456789")
        for e in score.elements
        if isinstance(e, gabc_mod.Divisio)
    ]
    return {"clef": clef, "notes": notes, "bars": bars}


def found_reading(readings) -> dict:
    clefs = [r.clef for r in readings if r.clef]
    notes: list[str] = []
    bars: list[str] = []
    for reading in readings:
        for element in reading.elements():
            # Test for each type rather than assuming "not a note" means a
            # bar. elements() also carries accidentals now, and an
            # Accidental has a .kind too - it is "flat" - so an else branch
            # here quietly filed every flat as a bar and took the bar score
            # down with it.
            if isinstance(element, staffread.ReadNote):
                notes.append(element.gabc_letter())
            elif isinstance(element, staffread.ReadBar):
                bars.append(element.kind)
    return {"clef": clefs[0] if clefs else "", "notes": notes, "bars": bars}


def pitch_only(token: str) -> str:
    """Strip kind, keep position — for the pitch-accuracy column."""
    return token[0].lower() if token else token


def seq_accuracy(gold: Sequence, found: Sequence) -> float:
    """How much of gold was found. RECALL, and only recall.

    Dividing the matched count by len(gold) means an invented note costs
    nothing: it simply fails to match, and the score does not move. Use
    seq_precision beside this whenever the count can run long, or a reader
    who over-fires looks accurate. Kept as recall rather than replaced,
    because the per-chant columns are read as "how much of this chant did
    we get", which is a recall question.
    """
    if not gold:
        return 1.0 if not found else 0.0
    matcher = SequenceMatcher(a=list(gold), b=list(found), autojunk=False)
    return sum(b.size for b in matcher.get_matching_blocks()) / len(gold)


def seq_precision(gold: Sequence, found: Sequence) -> float:
    """How much of what we reported was really there."""
    if not found:
        return 1.0 if not gold else 0.0
    matcher = SequenceMatcher(a=list(gold), b=list(found), autojunk=False)
    return sum(b.size for b in matcher.get_matching_blocks()) / len(found)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    manifest = args.samples.resolve() / "manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))

    print(f"evaluating the full reading on {len(entries)} samples\n")
    print(f"{'chant':>7} {'incipit':<24} {'clef':>9} {'notes':>7} {'shape':>7} {'bars':>7}")
    print("-" * 68)

    clef_right = 0
    note_totals = [0.0, 0]
    # Recall alone cannot fall when a note is invented, so carry precision
    # next to it - see seq_accuracy.
    prec_total = [0.0]
    shape_totals = [0.0, 0]
    bar_totals = [0.0, 0]

    for entry in entries:
        gold_text = (PROJECT_ROOT / entry["gabc_file"]).read_text(encoding="utf-8")
        gold = gold_reading(gold_text)

        try:
            readings, _ = staffread.read_page(PROJECT_ROOT / entry["image"])
        except Exception as exc:
            print(f"{entry['chant_id']:>7} FAILED — {exc}")
            continue
        found = found_reading(readings)

        clef_ok = found["clef"] == gold["clef"]
        clef_right += clef_ok

        # Pitch-only accuracy vs kind-aware accuracy. The second is the
        # harder number: it demands the right position AND the right kind
        # of note — square, diamond, quilisma, oriscus, stem and all.
        pitch_acc = seq_accuracy(
            [pitch_only(n) for n in gold["notes"]],
            [pitch_only(n) for n in found["notes"]],
        )
        shape_acc = seq_accuracy(gold["notes"], found["notes"])
        bar_acc = seq_accuracy(gold["bars"], found["bars"])
        pitch_prec = seq_precision(
            [pitch_only(n) for n in gold["notes"]],
            [pitch_only(n) for n in found["notes"]],
        )

        note_totals[0] += pitch_acc; note_totals[1] += 1
        prec_total[0] += pitch_prec
        shape_totals[0] += shape_acc; shape_totals[1] += 1
        bar_totals[0] += bar_acc; bar_totals[1] += 1

        print(
            f"{entry['chant_id']:>7} {entry['incipit'][:24]:<24} "
            f"{found['clef'] or '?':>4}/{gold['clef']:<4} "
            f"{pitch_acc * 100:6.1f}% {shape_acc * 100:6.1f}% {bar_acc * 100:6.1f}%"
        )
        if args.verbose and (not clef_ok or bar_acc < 1.0):
            print(f"        gold bars : {gold['bars']}")
            print(f"        found bars: {found['bars']}")

    n = note_totals[1] or 1
    print("\n" + "=" * 68)
    print(f"clef correct     : {clef_right}/{n}")
    print(f"mean pitch acc   : {note_totals[0] / n * 100:.1f}%  (recall)")
    print(f"mean pitch prec  : {prec_total[0] / n * 100:.1f}%  "          f"(how much of what we reported was really there)")
    print(f"mean shape acc   : {shape_totals[0] / n * 100:.1f}%")
    print(f"mean bar acc     : {bar_totals[0] / n * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

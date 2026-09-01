"""Measure the note-head detector against the corpus GABC.

The samples are GregoBase's own renderings of GABC we already hold, so the
correct pitch sequence is known exactly. This compares what the detector found
against that sequence and reports where it diverged — extra notes, missing
notes, or notes read one position out.

No API and no manual reading involved: this is a closed loop that can be run
after every change to the detector.

Usage:
    python scripts/evaluate_notes.py
    python scripts/evaluate_notes.py --samples work/samples/eval --verbose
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
from pipeline import notes as notes_mod  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = PROJECT_ROOT / "work" / "samples" / "eval"


def gold_pitches(gabc_text: str) -> list[str]:
    """The pitch letters a reader should find, in order."""
    return [n.pitch for n in gabc_mod.parse(gabc_text).notes]


def diff_summary(gold: Sequence[str], found: Sequence[str], limit: int = 10) -> list[str]:
    """Describe how the detected sequence differs from the expected one."""
    lines: list[str] = []
    matcher = SequenceMatcher(a=list(gold), b=list(found), autojunk=False)

    off_by_one = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        expected = "".join(gold[i1:i2])
        actual = "".join(found[j1:j2])
        if tag == "replace":
            # A one-position misreading is the signature error; count it
            # separately because it points at geometry, not at detection.
            for a, b in zip(gold[i1:i2], found[j1:j2]):
                if abs(ord(a) - ord(b)) == 1:
                    off_by_one += 1
            lines.append(f"  at {i1}: expected {expected!r}, found {actual!r}")
        elif tag == "delete":
            lines.append(f"  at {i1}: missed {expected!r}")
        else:
            lines.append(f"  at {i1}: extra {actual!r}")

    if off_by_one:
        lines.insert(0, f"  {off_by_one} note(s) off by exactly one position")
    return lines[: limit + 1]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)

    manifest_path = args.samples.resolve() / "manifest.json"
    if not manifest_path.exists():
        print(f"no manifest at {manifest_path}")
        return 1
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.limit:
        entries = entries[: args.limit]

    print(f"evaluating the note detector on {len(entries)} samples\n")

    exact = 0
    count_ok = 0
    total_gold = total_matched = 0
    results = []

    for i, entry in enumerate(entries, 1):
        image = PROJECT_ROOT / entry["image"]
        gold_text = (PROJECT_ROOT / entry["gabc_file"]).read_text(encoding="utf-8")
        gold = gold_pitches(gold_text)

        try:
            found_notes, warnings = notes_mod.detect_notes(image)
        except Exception as exc:
            print(f"[{i:2d}] {entry['chant_id']:>6} FAILED — {exc}")
            continue

        found = [n.position for n in found_notes]
        matcher = SequenceMatcher(a=gold, b=found, autojunk=False)
        matched = sum(block.size for block in matcher.get_matching_blocks())
        accuracy = matched / len(gold) if gold else 0.0

        total_gold += len(gold)
        total_matched += matched
        if len(gold) == len(found):
            count_ok += 1
        if gold == found:
            exact += 1

        status = "OK  " if gold == found else "DIFF"
        print(
            f"[{i:2d}] {entry['chant_id']:>6} {entry['incipit'][:34]:<34} {status} "
            f"{accuracy * 100:5.1f}%  expected {len(gold):>3}, found {len(found):>3}"
        )

        if gold != found and args.verbose:
            for line in diff_summary(gold, found):
                print(f"      {line}")
            print(f"      gold : {''.join(gold)}")
            print(f"      found: {''.join(found)}")

        results.append({
            "chant_id": entry["chant_id"],
            "incipit": entry["incipit"],
            "expected_notes": len(gold),
            "found_notes": len(found),
            "accuracy": round(accuracy, 4),
            "exact": gold == found,
        })

    overall = total_matched / total_gold if total_gold else 0.0
    # Recall alone flatters a detector that over-fires. `matched/len(gold)`
    # cannot fall when a note is INVENTED - the invention just fails to
    # match - so a page reporting 108 notes where gold has 104 still scored
    # 97%. That number was read as "the notes are right" and sent work in
    # the wrong direction for a while; the syllable diagnostic said 15% of
    # syllables carried a wrong note, which cannot be true of 12 bad notes
    # in 829, and the contradiction was what exposed it.
    #
    # So report precision beside it. This is still a DETECTOR-stage figure:
    # it scores notes.detect_notes() against gold and never sees the
    # ordering, grouping or ornament that the transcription adds on top.
    # For transcription-level truth use scripts/diagnose_alignment.py,
    # whose buckets reconcile with evaluate_alignment.py exactly.
    total_found = sum(r["found_notes"] for r in results)
    precision = total_matched / total_found if total_found else 0.0
    f1 = (2 * precision * overall / (precision + overall)
          if precision + overall else 0.0)
    print("\n" + "=" * 66)
    print(f"chants transcribed exactly : {exact}/{len(results)}")
    print(f"chants with the right count: {count_ok}/{len(results)}")
    print(f"overall note accuracy      : {overall * 100:.1f}% "
          f"({total_matched}/{total_gold} notes found)")
    print(f"  precision                : {precision * 100:.1f}% "
          f"({total_found - total_matched} invented of {total_found} reported)")
    print(f"  F1                       : {f1 * 100:.1f}%")
    print("  (detector stage only - see diagnose_alignment.py for the "
          "finished transcription)")

    report = args.samples.resolve() / "note_detection.json"
    report.write_text(
        json.dumps(
            {"exact": exact, "total": len(results), "overall_accuracy": overall,
             "results": results},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"report: {report.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

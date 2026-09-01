"""Fit the note detector's erosion kernel against known-correct chants.

The kernel size that isolates note heads depends on how large a head is
relative to the staff spacing, which is a property of the typeface, not
something to guess at. Since the samples are renderings of GABC we already
hold, the correct note sequence is known, and the parameter can simply be
fitted.

Reports accuracy across a sweep so the choice is visible rather than tuned
until a single number looks good.

Usage:
    python scripts/tune_notes.py --samples work/samples/eval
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


def score_threshold(entries, threshold: float) -> tuple[float, float, float, int]:
    """Return (F1, recall, precision, exact chants) at this threshold.

    Accuracy alone is the wrong objective here: recall was already near
    perfect while the detector emitted half again as many notes as exist, and
    a recall-only score rewards exactly that. F1 balances the two.
    """
    total_gold = total_found = total_matched = 0
    exact = 0

    for entry in entries:
        image = PROJECT_ROOT / entry["image"]
        gold_text = (PROJECT_ROOT / entry["gabc_file"]).read_text(encoding="utf-8")
        gold = [n.pitch for n in gabc_mod.parse(gold_text).notes]

        try:
            found_notes, _ = notes_mod.detect_notes(image, score_threshold=threshold)
        except Exception:
            total_gold += len(gold)
            continue

        found = [n.position for n in found_notes]
        matcher = SequenceMatcher(a=gold, b=found, autojunk=False)
        matched = sum(block.size for block in matcher.get_matching_blocks())

        total_gold += len(gold)
        total_found += len(found)
        total_matched += matched
        if gold == found:
            exact += 1

    recall = total_matched / total_gold if total_gold else 0.0
    precision = total_matched / total_found if total_found else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )
    return f1, recall, precision, exact


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--start", type=float, default=0.20)
    parser.add_argument("--stop", type=float, default=0.80)
    parser.add_argument("--step", type=float, default=0.05)
    args = parser.parse_args(argv)

    manifest = args.samples.resolve() / "manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    print(f"sweeping the match threshold over {len(entries)} samples\n")
    print(f"{'thresh':>7}  {'F1':>7}  {'recall':>8}  {'precision':>10}  {'exact':>7}")
    print("-" * 50)

    best = (0.0, -1.0)
    threshold = args.start
    while threshold <= args.stop + 1e-9:
        f1, recall, precision, exact = score_threshold(entries, threshold)
        marker = ""
        if f1 > best[1]:
            best = (threshold, f1)
            marker = "  <-"
        print(
            f"{threshold:7.2f}  {f1 * 100:6.1f}%  {recall * 100:7.1f}%  "
            f"{precision * 100:9.1f}%  {exact:3d}/{len(entries):<3}{marker}"
        )
        threshold += args.step

    print(f"\nbest threshold = {best[0]:.2f} at F1 {best[1] * 100:.1f}%")
    print("set pipeline/notes.py SCORE_THRESHOLD to this value if it improves on the current one")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

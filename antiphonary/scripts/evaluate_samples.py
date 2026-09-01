"""Measure transcription accuracy against GregoBase's own renderings.

This is the iteration loop. For each sample it recognises the rendered image,
compares the result against the corpus GABC that produced that render, and —
when they differ — says exactly which note or syllable is wrong, so the next
prompt change is aimed at a real failure rather than a guess.

Accuracy is reported at three levels, because they call for different fixes:

    pitch   the melody: are the notes on the right staff positions?
    shape   adds note shapes and accidentals (quilisma, liquescent, flat)
    full    adds rhythm marks (mora dots, episemas)

A run "passes" when `--require` consecutive samples match exactly at the
chosen level. Consecutive matters: one lucky chant proves nothing.

Transcriptions are cached per image, so re-running to inspect a diff costs
nothing. Use --refresh after changing the prompt.

Usage:
    python scripts/evaluate_samples.py
    python scripts/evaluate_samples.py --level pitch --require 10
    python scripts/evaluate_samples.py --refresh --verbose
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import gabc as gabc_mod  # noqa: E402
from pipeline import recognize as recognize_mod  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "work" / "samples" / "gregobase"
REPORT_PATH = PROJECT_ROOT / "work" / "samples" / "evaluation.json"


def load_manifest(samples_dir: Path) -> list[dict]:
    manifest = samples_dir / "manifest.json"
    if not manifest.exists():
        raise SystemExit(
            f"no manifest at {manifest}\n"
            "run: python scripts/fetch_gregobase_samples.py --count 12"
        )
    return json.loads(manifest.read_text(encoding="utf-8"))


def transcribe(
    entry: dict, client, refresh: bool, effort: str
) -> recognize_mod.Transcription:
    """Recognise one sample, reusing the cached result unless refreshing."""
    image = PROJECT_ROOT / entry["image"]
    cache = image.with_suffix(".transcription.json")

    if cache.exists() and not refresh:
        data = json.loads(cache.read_text(encoding="utf-8"))
        return recognize_mod.Transcription(**data)

    result = recognize_mod.recognize_image(image, client=client, effort=effort)
    cache.write_text(result.to_json(), encoding="utf-8")
    return result


def diagnose(gold: str, actual: str, limit: int = 12) -> list[str]:
    """Explain a mismatch in terms a prompt change can act on."""
    lines: list[str] = []

    pitch = gabc_mod.compare(gold, actual, level="pitch")
    shape = gabc_mod.compare(gold, actual, level="shape")
    full = gabc_mod.compare(gold, actual, level="full")

    lines.append(
        f"pitch {pitch.accuracy * 100:5.1f}%  "
        f"shape {shape.accuracy * 100:5.1f}%  "
        f"full {full.accuracy * 100:5.1f}%  "
        f"lyrics {full.text_similarity * 100:5.1f}%"
    )

    if pitch.syllable_count_expected != pitch.syllable_count_actual:
        lines.append(
            f"  syllable count: expected {pitch.syllable_count_expected}, "
            f"got {pitch.syllable_count_actual}"
        )

    # Report the strictest level that is still clean, then the differences at
    # the first level that is not — that localises the failure to one category.
    if pitch.differences:
        lines.append(f"  melody differences ({len(pitch.differences)}):")
        for diff in pitch.differences[:limit]:
            lines.append(f"    {diff}")
    elif shape.differences:
        lines.append(f"  melody correct; shape differences ({len(shape.differences)}):")
        for diff in shape.differences[:limit]:
            lines.append(f"    {diff}")
    elif full.differences:
        lines.append(f"  melody and shapes correct; rhythm differences ({len(full.differences)}):")
        for diff in full.differences[:limit]:
            lines.append(f"    {diff}")

    # Syllable-level view, which distinguishes a lyric misreading from a note
    # misreading even when the counts happen to line up.
    rows = gabc_mod.compare_syllables(gold, actual)
    bad = [r for r in rows if r[0] != "ok"]
    if bad:
        lines.append(f"  syllables differing ({len(bad)} of {len(rows)}):")
        for status, expected, got in bad[:limit]:
            lines.append(f"    [{status}] expected {expected!r}  got {got!r}")

    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--level", default="pitch",
                        choices=["pitch", "shape", "full"],
                        help="strictness a sample must meet to count as correct")
    parser.add_argument("--require", type=int, default=10,
                        help="consecutive exact matches needed to pass")
    parser.add_argument("--refresh", action="store_true",
                        help="re-transcribe instead of using cached results")
    parser.add_argument("--effort", default="high",
                        choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--verbose", action="store_true",
                        help="print the full GABC for every mismatch")
    parser.add_argument("--limit", type=int, help="only evaluate the first N samples")
    args = parser.parse_args(argv)

    entries = load_manifest(args.samples)
    if args.limit:
        entries = entries[: args.limit]

    needs_api = args.refresh or any(
        not (PROJECT_ROOT / e["image"]).with_suffix(".transcription.json").exists()
        for e in entries
    )
    client = None
    if needs_api:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print(
                "ANTHROPIC_API_KEY is not set, and some samples have no cached\n"
                "transcription yet.\n\n"
                "Set it in this shell:\n"
                '    $env:ANTHROPIC_API_KEY = "<your key>"\n\n'
                "or persist it for future sessions:\n"
                '    setx ANTHROPIC_API_KEY "<your key>"\n'
            )
            return 2
        client = recognize_mod._client()

    print(f"evaluating {len(entries)} samples at '{args.level}' level\n")

    results: list[dict] = []
    streak = best_streak = 0
    exact_total = 0

    for i, entry in enumerate(entries, 1):
        gold = (PROJECT_ROOT / entry["gabc_file"]).read_text(encoding="utf-8")
        result = transcribe(entry, client, args.refresh, args.effort)

        header = (
            f"[{i:2d}/{len(entries)}] {entry['chant_id']:>6} "
            f"{entry['incipit'][:40]:<40}"
        )

        if result.error:
            print(f"{header} ERROR — {result.error}")
            streak = 0
            results.append({
                "chant_id": entry["chant_id"], "incipit": entry["incipit"],
                "error": result.error, "exact": False,
            })
            continue

        comparison = gabc_mod.compare(gold, result.gabc, level=args.level)
        exact = comparison.exact
        if exact:
            streak += 1
            exact_total += 1
            best_streak = max(best_streak, streak)
            print(f"{header} OK    {comparison.accuracy * 100:5.1f}%  "
                  f"(streak {streak})")
        else:
            streak = 0
            print(f"{header} DIFF  {comparison.accuracy * 100:5.1f}%")
            for line in diagnose(gold, result.gabc):
                print(f"        {line}")
            if args.verbose:
                print(f"        gold  : {gabc_mod.normalize(gold)[:300]}")
                print(f"        actual: {gabc_mod.normalize(result.gabc)[:300]}")
            if result.uncertainties:
                for note in result.uncertainties[:3]:
                    print(f"        model flagged: {note}")

        results.append({
            "chant_id": entry["chant_id"],
            "incipit": entry["incipit"],
            "exact": exact,
            "accuracy": round(comparison.accuracy, 4),
            "level": args.level,
            "confidence": result.confidence,
            "n_differences": len(comparison.differences),
            "text_similarity": comparison.text_similarity,
            "usage": result.usage,
        })

    total = len(results)
    accuracies = [r["accuracy"] for r in results if "accuracy" in r]
    mean_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0

    print("\n" + "=" * 68)
    print(f"exact matches      : {exact_total}/{total}")
    print(f"mean {args.level} accuracy: {mean_accuracy * 100:.1f}%")
    print(f"longest streak     : {best_streak} (need {args.require})")

    cached_reads = sum(r.get("usage", {}).get("cache_read_input_tokens", 0) for r in results)
    if cached_reads:
        print(f"cache reads        : {cached_reads:,} tokens")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(
            {
                "level": args.level,
                "required_streak": args.require,
                "exact": exact_total,
                "total": total,
                "mean_accuracy": mean_accuracy,
                "best_streak": best_streak,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"report             : {REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")

    if best_streak >= args.require:
        print(f"\nPASS — {best_streak} consecutive exact matches at '{args.level}' level")
        return 0
    print(f"\nNOT YET — best run of {best_streak}, need {args.require}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

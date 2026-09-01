"""Transcribe chant images in batches without an API key.

`pipeline/recognize.py` calls the Claude API and caches each result next to its
image as `{stem}.transcription.json`. Everything downstream — evaluation,
reconciliation, the editor — reads that cache, not the API.

So the API is not actually required: anything that can write those cache files
can drive the pipeline. This module provides that route, for an agent reading
the images directly and returning transcriptions in batches.

    # 1. what still needs transcribing, and the instructions to follow
    python scripts/batch_transcribe.py list --samples work/samples/gregobase

    # 2. ingest transcriptions produced by reading those images
    python scripts/batch_transcribe.py ingest batch.json

    # 3. evaluate exactly as if the API had produced them
    python scripts/evaluate_samples.py --require 10

The ingest format is a JSON array; `syllables`, `confidence` and
`uncertainties` are optional:

    [
      {
        "image": "work/samples/gregobase/16233.png",
        "clef": "c4",
        "gabc": "(c4)Rex(g) pa(fd)ci(e)fi(fg)cus(g) *(,) ...",
        "confidence": 0.9,
        "uncertainties": ["'vultum': j or i"]
      }
    ]

Ingested entries are marked with `model: "manual-vision"` so a transcription
made this way is never mistaken for an API result in the provenance record.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import gabc as gabc_mod  # noqa: E402
from pipeline import recognize as recognize_mod  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANUAL_MODEL = "manual-vision"


def cache_path(image: Path) -> Path:
    return image.with_suffix(".transcription.json")


def pending(images: Sequence[Path], redo: bool = False) -> list[Path]:
    return [img for img in images if redo or not cache_path(img).exists()]


def collect_images(target: Path) -> list[Path]:
    if target.is_file() and target.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        return [target]
    if target.is_file():  # a manifest
        entries = json.loads(target.read_text(encoding="utf-8"))
        return [PROJECT_ROOT / e["image"] for e in entries]
    manifest = target / "manifest.json"
    if manifest.exists():
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        return [PROJECT_ROOT / e["image"] for e in entries]
    return sorted(
        p for p in target.glob("*")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def cmd_list(args: argparse.Namespace) -> int:
    images = collect_images(args.samples)
    todo = pending(images, args.redo)

    print(f"{len(images)} image(s), {len(todo)} awaiting transcription\n")
    if not todo:
        print("nothing to do; pass --redo to re-transcribe")
        return 0

    for image in todo:
        line = f"  {image.relative_to(PROJECT_ROOT).as_posix()}"
        if not args.no_detector:
            pitches = recognize_mod.detected_pitches_for(image)
            if pitches:
                line += f"\n      measured positions ({len(pitches)}): {' '.join(pitches)}"
            else:
                line += "\n      measured positions: none (detector found nothing)"
        print(line)

    print(
        "\nRead each image and return one JSON object per image, following\n"
        "the rules in prompts/gabc_system.md.\n\n"
        "The measured positions above come from the note detector, which reads\n"
        "each head's position against the ruled lines. Treat them as the\n"
        "authority on pitch and depart from them only where the image plainly\n"
        "disagrees. They are not authoritative on anything else — syllables,\n"
        "neume grouping, note shapes, accidentals and bar heights are yours to\n"
        "read, and the detector both misses notes and invents them.\n\n"
        "Then ingest the array:\n\n"
        "    python scripts/batch_transcribe.py ingest batch.json\n"
    )
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    payload = json.loads(Path(args.batch).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = [payload]

    written = 0
    problems_found = 0
    for entry in payload:
        image = Path(entry["image"])
        if not image.is_absolute():
            image = PROJECT_ROOT / image
        if not image.exists():
            print(f"  {entry['image']}: image not found; skipped")
            continue

        gabc_text = entry.get("gabc", "").strip()
        if not gabc_text:
            print(f"  {image.name}: no gabc supplied; skipped")
            continue

        score = gabc_mod.parse(gabc_text)
        syllables = entry.get("syllables")
        if not syllables:
            # Derive the syllable breakdown from the GABC so the
            # self-consistency check still has two views to compare.
            syllables = [
                {
                    "text": syl.text,
                    "notation": "".join(str(e) for e in syl.elements),
                }
                for syl in score.syllables
            ]

        result = recognize_mod.Transcription(
            image=image.resolve().relative_to(PROJECT_ROOT).as_posix(),
            clef=entry.get("clef") or (str(score.clef) if score.clef else ""),
            gabc=gabc_text,
            syllables=syllables,
            confidence=float(entry.get("confidence", 0.0) or 0.0),
            uncertainties=entry.get("uncertainties", []) or [],
            model=MANUAL_MODEL,
        )

        problems = recognize_mod.self_check(result)
        cache_path(image).write_text(result.to_json(), encoding="utf-8")
        written += 1

        note = f"{len(score.notes)} notes, {len([s for s in score.syllables if s.text])} syllables"
        print(f"  {image.name}: {result.clef or '?'}, {note}")
        for problem in problems:
            problems_found += 1
            print(f"      check: {problem}")

    print(f"\n{written} transcription(s) cached")
    if problems_found:
        print(f"{problems_found} self-consistency issue(s) — review before trusting")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="show images awaiting transcription")
    p_list.add_argument("--samples", type=Path,
                        default=PROJECT_ROOT / "work" / "samples" / "gregobase")
    p_list.add_argument("--redo", action="store_true")
    p_list.add_argument("--no-detector", action="store_true",
                        help="omit the measured staff positions")
    p_list.set_defaults(func=cmd_list)

    p_ingest = sub.add_parser("ingest", help="cache transcriptions from a JSON batch")
    p_ingest.add_argument("batch", type=Path)
    p_ingest.set_defaults(func=cmd_ingest)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

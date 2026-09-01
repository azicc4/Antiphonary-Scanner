"""Build a template library for the large decorated capitals.

Every chant opens with a very large ornamental capital standing left of the
clef; the printed lyric line continues without it, so OCR reads 'Uem' where
the page says 'QUem'. Windows OCR cannot read these glyphs at any
magnification — tried and measured — because they are display letters, not
text.

They are, however, *rendered glyphs*: the same letter is drawn identically
everywhere. So they get templates, exactly like the clefs. The label comes
free from the corpus: the gold GABC's first syllable begins with the letter
the capital carries.

Run this once, and again whenever new labelled samples are added — coverage
grows with the sample set.

Usage:
    python scripts/build_initial_templates.py
    python scripts/build_initial_templates.py --samples work/samples/eval
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import gabc as gabc_mod  # noqa: E402
from pipeline import preprocess, staffread  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "pipeline" / "data"
DEFAULT_SAMPLES = PROJECT_ROOT / "work" / "samples" / "eval"

# Templates are stored at a fixed height so matching is scale-free.
REF_HEIGHT = 96


def gold_initial(gabc_text: str) -> str:
    """The capital's letter, from the first syllable of the gold GABC."""
    score = gabc_mod.parse(gabc_text)
    for syllable in score.syllables:
        text = syllable.text.strip()
        if not text:
            continue
        plain = "".join(
            ch for ch in unicodedata.normalize("NFKD", text)
            if not unicodedata.combining(ch)
        )
        letters = [ch for ch in plain if ch.isalpha()]
        if letters:
            return letters[0].upper()
    return ""


def find_initial_box(binary, staves) -> tuple[int, int, int, int] | None:
    """Locate the decorated capital: the big component left of the staff."""
    if not staves:
        return None
    staff = staves[0]
    spacing = float(staff.spacing)
    staff_left, _ = staffread.staff_extent(binary, staff)

    ink = (binary < 128).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)

    best = None
    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]
        if area < 1.5 * spacing * spacing:
            continue
        if x + w > staff_left + 0.5 * spacing:
            continue
        if h < 1.5 * spacing:
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return None
    return best[0], best[1], best[2], best[3]


def normalise(binary, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop the glyph and scale it to the reference height."""
    x, y, w, h = box
    pad = 4
    crop = binary[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    ink = (crop < 128).astype(np.uint8) * 255
    scale = REF_HEIGHT / max(1, ink.shape[0])
    return cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    args = parser.parse_args(argv)

    manifest = args.samples.resolve() / "manifest.json"
    if not manifest.exists():
        print(f"no manifest at {manifest}")
        return 1
    entries = json.loads(manifest.read_text(encoding="utf-8"))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict] = {}
    meta_path = DATA_DIR / "initial_templates.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    added = skipped = 0
    for entry in entries:
        image = PROJECT_ROOT / entry["image"]
        gold = (PROJECT_ROOT / entry["gabc_file"]).read_text(encoding="utf-8")
        letter = gold_initial(gold)
        if not letter:
            skipped += 1
            continue

        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            skipped += 1
            continue
        binary = preprocess.sauvola_threshold(gray)
        staves, _ = preprocess.detect_staves(binary)
        box = find_initial_box(binary, staves)
        if box is None:
            print(f"  {entry['chant_id']:>6} {letter}: no capital found")
            skipped += 1
            continue

        glyph = normalise(binary, box)
        # Keep the first clean example of each letter; later ones only
        # replace it if they are larger (more detail to match against).
        existing = meta.get(letter)
        if existing and existing.get("width", 0) >= glyph.shape[1]:
            continue

        out = DATA_DIR / f"initial_{letter}.png"
        cv2.imwrite(str(out), glyph)
        meta[letter] = {
            "letter": letter,
            "source_chant": entry["chant_id"],
            "width": int(glyph.shape[1]),
            "height": int(glyph.shape[0]),
            "ref_height": REF_HEIGHT,
        }
        added += 1
        print(f"  {entry['chant_id']:>6} {letter}: {glyph.shape[1]}x{glyph.shape[0]}")

    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\n{added} template(s) written, {skipped} skipped")
    print(f"letters covered: {' '.join(sorted(meta))}")
    print(f"metadata: {meta_path.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

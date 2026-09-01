"""Overlay GABC staff-position guides on a chant image.

Reading a pitch off square notation means judging whether a note's centre sits
on a line or in a space, and counting lines from the bottom. Done by eye at
render scale that is error-prone, and being one position out is the single most
damaging mistake a transcription can make.

This draws the answer onto the image: a labelled guide at every GABC position
(a–m) for each staff, so a note can be read off directly instead of estimated.

    b d f h   the four staff lines, bottom to top
    a c e g i the space below, the three interior spaces, the space above
    j k l m   ledger positions above the staff

The output is upscaled, because the guides are only useful if the labels are
legible.

Usage:
    python scripts/annotate_staff.py work/samples/eval/16215.png
    python scripts/annotate_staff.py work/samples/eval/ --out work/annotated
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "work" / "annotated"

# Positions above the top staff line, in half-space steps.
ABOVE = ["i", "j", "k", "l", "m"]

LINE_COLOUR = (150, 150, 255)     # positions that fall on a staff line
SPACE_COLOUR = (255, 190, 120)    # positions that fall in a space
LABEL_COLOUR = (0, 0, 200)


def position_map(line_y: Sequence[float], spacing: float) -> list[tuple[str, float, bool]]:
    """Map each GABC letter to a y coordinate for one staff.

    `line_y` is top-to-bottom, so line_y[0] is the top line (h) and line_y[3]
    the bottom line (b). Returns (letter, y, is_line) low pitch to high.
    """
    bottom = line_y[3]
    half = spacing / 2.0

    # The four lines are d, f, h, j: the thirteen positions sit centred on the
    # staff, with a and b below it and k, l, m above. See notes.BOTTOM_LINE_INDEX.
    positions: list[tuple[str, float, bool]] = []
    for index, letter in enumerate("abcdefghijklm"):
        steps = index - "abcdefghijklm".index("d")   # half-spaces above the bottom line
        y = bottom - steps * half
        is_line = letter in "dfhj"
        positions.append((letter, y, is_line))
    return positions


def annotate(image_path: Path, out_path: Path, scale: float = 2.0) -> int:
    """Draw guides for every staff found. Returns the number of staves."""
    original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if original is None:
        raise ValueError(f"could not read {image_path}")

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    binary = preprocess.sauvola_threshold(gray)
    staves, warnings = preprocess.detect_staves(binary)

    canvas = cv2.resize(
        original, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
    )
    # Lighten the notation so the guides read on top of it without hiding it.
    canvas = cv2.addWeighted(canvas, 0.55, np.full_like(canvas, 255), 0.45, 0)

    height, width = canvas.shape[:2]
    label_gutter = int(46 * scale / 2)
    padded = cv2.copyMakeBorder(
        canvas, 0, 0, label_gutter, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )

    for staff in staves:
        positions = position_map(staff.line_y, staff.spacing)
        for letter, y, is_line in positions:
            yy = int(round(y * scale))
            if not (0 <= yy < height):
                continue
            colour = LINE_COLOUR if is_line else SPACE_COLOUR

            # Dashed, so the guide never masks a note it crosses.
            for x in range(label_gutter, padded.shape[1], 18):
                cv2.line(padded, (x, yy), (min(x + 9, padded.shape[1] - 1), yy),
                         colour, 1, cv2.LINE_AA)

            cv2.putText(
                padded, letter, (4, yy + 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * scale / 2, LABEL_COLOUR, max(1, int(scale / 2)), cv2.LINE_AA,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), padded)

    if warnings:
        for warning in warnings:
            print(f"    note: {warning}")
    return len(staves)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scale", type=float, default=2.0)
    args = parser.parse_args(argv)

    out_root = args.out.resolve()
    if args.target.is_file():
        images = [args.target]
    else:
        images = sorted(
            p for p in args.target.glob("*")
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            and ".transcription" not in p.name
        )

    if not images:
        print(f"no images under {args.target}")
        return 1

    for image in images:
        out_path = out_root / f"{image.stem}_guides.png"
        try:
            n = annotate(image, out_path, args.scale)
        except Exception as exc:
            print(f"{image.name}: FAILED — {exc}")
            continue
        print(f"{image.name}: {n} staff/staves -> {out_path.relative_to(PROJECT_ROOT).as_posix()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

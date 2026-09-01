"""Draw detected note heads onto a chant image.

Accuracy numbers say how many notes were right; they do not say *why* the rest
were wrong. This renders the detector's own view — every head it found, with
the staff position it read — so a failure can be identified as a missed
ligature, a stray letter, the custos, or a misjudged position, each of which
needs a different fix.

Usage:
    python scripts/preview_notes.py work/samples/eval/16215.png
    python scripts/preview_notes.py work/pdf/Jubilate-Deo/pages/page_005.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import notes as notes_mod  # noqa: E402
from pipeline import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "work" / "preview"


def preview(image_path: Path, out_path: Path, scale: float = 1.6) -> int:
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"could not read {image_path}")

    binary = preprocess.sauvola_threshold(gray)
    staves, _ = preprocess.detect_staves(binary)
    found, _ = notes_mod.detect_notes(image_path)

    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    canvas = cv2.addWeighted(canvas, 0.45, np.full_like(canvas, 255), 0.55, 0)

    # The staff each detection was measured against.
    for staff in staves:
        for y in staff.line_y:
            cv2.line(canvas, (0, int(y)), (canvas.shape[1], int(y)),
                     (230, 200, 200), 1, cv2.LINE_AA)

    for note in found:
        cv2.circle(canvas, (int(note.x), int(note.y)), 5, (0, 0, 220), 2, cv2.LINE_AA)
        cv2.putText(canvas, note.position, (int(note.x) - 5, int(note.y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 0, 0), 1, cv2.LINE_AA)

    canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return len(found)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--scale", type=float, default=1.6)
    args = parser.parse_args(argv)

    images = (
        [args.target] if args.target.is_file()
        else sorted(p for p in args.target.glob("*.png"))
    )
    for image in images:
        out_path = args.out.resolve() / f"{image.stem}_notes.png"
        n = preview(image, out_path, args.scale)
        print(f"{image.name}: {n} note heads -> {out_path.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

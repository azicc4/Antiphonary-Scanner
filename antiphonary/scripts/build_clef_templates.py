"""Extract clef templates from samples whose clef is known from the corpus.

The C and F clefs in this notation are too similar in size and profile for
geometric rules to separate reliably — both are ~1.7 spaces tall with tapered
row profiles. But they are *rendered glyphs*, identical wherever they appear,
which is exactly the case template correlation solves.

This cuts a line-removed, scale-normalised patch around the clef of chosen
gold-labelled samples and stores one template per clef kind under
pipeline/data/, with the glyph's line-anchor offset recorded alongside.

Usage:
    python scripts/build_clef_templates.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import store  # noqa: E402
from pipeline import gabc as gabc_mod  # noqa: E402
from pipeline import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "pipeline" / "data"
SAMPLES = PROJECT_ROOT / "work" / "samples" / "eval"

# Reference spacing every template (and every match) is normalised to.
REF_SPACING = 32.0

# Sample chants whose first staff carries a clean, initial-free clef of each
# kind. Verified by eye against the gold GABC.
SOURCES = {"c": 4483, "f": 4470}


def clef_window(image_path: Path) -> tuple[np.ndarray, "object", float]:
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    binary = preprocess.sauvola_threshold(gray)
    staves, _ = preprocess.detect_staves(binary)
    staff = staves[0]
    spacing = float(staff.spacing)

    ink = (binary < 128).astype(np.uint8)
    band = ink[
        int(max(0, staff.line_y[0] - spacing)):int(staff.line_y[3] + spacing), :
    ]
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(15, binary.shape[1] // 25), 1)
    )
    lines_only = cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel)
    columns = np.flatnonzero(lines_only.sum(axis=0) > 0)
    staff_left = float(columns[0])

    return binary, staff, staff_left


def strip_lines(patch: np.ndarray) -> np.ndarray:
    """Remove full-width horizontal runs (staff lines) from a binary patch."""
    ink = (patch < 128).astype(np.uint8)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(10, int(patch.shape[1] * 0.9)), 1)
    )
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    return cv2.subtract(ink, lines)


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict] = {}

    with store.session() as conn:
        for kind, chant_id in SOURCES.items():
            gold = conn.execute(
                "SELECT gabc FROM gregobase_chants WHERE id = ?", (chant_id,)
            ).fetchone()["gabc"]
            clef = gabc_mod.parse(gold).clef
            assert clef is not None and clef.kind == kind, (
                f"sample {chant_id} does not carry a {kind} clef (has {clef})"
            )

            image = SAMPLES / f"{chant_id}.png"
            binary, staff, staff_left = clef_window(image)
            spacing = float(staff.spacing)

            # The clef's line, from the gold label: line N counts from the
            # bottom, staff.line_y is top-to-bottom.
            line_y = staff.line_y[4 - clef.line]

            y0 = int(line_y - 1.25 * spacing)
            y1 = int(line_y + 1.25 * spacing)
            x0 = int(staff_left - 0.1 * spacing)
            x1 = int(staff_left + 1.35 * spacing)
            patch = binary[y0:y1, x0:x1]
            glyph = strip_lines(patch) * 255

            scale = REF_SPACING / spacing
            glyph = cv2.resize(
                glyph, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )

            out = DATA_DIR / f"clef_{kind}.png"
            cv2.imwrite(str(out), glyph)
            meta[kind] = {
                "source_chant": chant_id,
                "clef": str(clef),
                # The glyph's line sits at the vertical centre of the patch.
                "anchor_y": glyph.shape[0] / 2.0,
                "ref_spacing": REF_SPACING,
            }
            print(f"{kind}: {out.name} {glyph.shape[1]}x{glyph.shape[0]} "
                  f"from chant {chant_id} ({clef})")

    (DATA_DIR / "clef_templates.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"metadata: {DATA_DIR / 'clef_templates.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

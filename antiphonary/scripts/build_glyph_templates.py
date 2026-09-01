"""Extract templates for fused liquescent glyphs (epiphonus, cephalicus).

The epiphonus — a podatus whose lower note is the small liquescent head,
written `-eg` — is a single fused glyph in this typeface. Measured against
the corpus, neither head size nor stacking geometry separates it from a
regular podatus: the small head measures nearly full-size at the detection
centre, and the fusion drags the upper head's centroid down so its pitch
misreads too. Like the clefs, it is a *rendered glyph*, identical wherever
it appears — so it gets a template.

The template is cut from chant 15755, whose gold GABC places three `-eg`
groups; the second staff's instance is initial-free and clean.

Usage:
    python scripts/build_glyph_templates.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import notes as notes_mod  # noqa: E402
from pipeline import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "pipeline" / "data"
REF_SPACING = 32.0

# Where the template comes from: (image, staff index, which stacked pair).
SOURCE_IMAGE = PROJECT_ROOT / "work" / "samples" / "eval" / "15755.png"
SOURCE_STAFF = 1


def strip_lines(band: np.ndarray, width: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, width // 25), 1))
    lines = cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel)
    out = cv2.subtract(band, lines)
    heal = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, heal)


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    gray = cv2.imread(str(SOURCE_IMAGE), cv2.IMREAD_GRAYSCALE)
    binary = preprocess.sauvola_threshold(gray)
    staves, _ = preprocess.detect_staves(binary)
    staff = staves[SOURCE_STAFF]
    spacing = float(staff.spacing)

    detections = notes_mod.detect_notes_on_staff(binary, staff, SOURCE_STAFF)

    # The epiphonus shows up as a stacked pair whose two heads both measure
    # short (the 0.77 signature) — find the first such pair on this staff.
    from pipeline import staffread as sr

    full_h = spacing * notes_mod.HEAD_HEIGHT_RATIO
    pair = None
    ordered = sorted(detections, key=lambda d: d.x)
    for a, b in zip(ordered, ordered[1:]):
        if abs(a.x - b.x) > 0.45 * spacing:
            continue
        _, ha = sr._head_size_at(binary, a.x, a.y, spacing)
        _, hb = sr._head_size_at(binary, b.x, b.y, spacing)
        if ha <= 0.82 * full_h and hb <= 0.82 * full_h:
            pair = (a, b) if a.y > b.y else (b, a)   # (lower, upper)
            break
    if pair is None:
        print("no epiphonus-like pair found; template not built")
        return 1

    lower, upper = pair
    cx = (lower.x + upper.x) / 2.0

    x0 = int(cx - 0.65 * spacing)
    x1 = int(cx + 0.65 * spacing)
    y0 = int(upper.y - 0.75 * spacing)
    y1 = int(lower.y + 0.75 * spacing)

    ink = (binary < 128).astype(np.uint8)
    band = strip_lines(ink, binary.shape[1])
    patch = band[y0:y1, x0:x1] * 255

    scale = REF_SPACING / spacing
    patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    out = DATA_DIR / "glyph_epiphonus.png"
    cv2.imwrite(str(out), patch)

    meta = {
        "source": str(SOURCE_IMAGE.name),
        "ref_spacing": REF_SPACING,
        # Head centres relative to the template's top-left, at ref spacing.
        "lower_y": (lower.y - y0) * scale,
        "upper_y": (upper.y - y0) * scale,
        "centre_x": (cx - x0) * scale,
        # The true interval, from the gold GABC: -e to g is a THIRD, so the
        # upper head sits two positions above the lower — the match anchors
        # positions, overriding the fused blob's misleading centroids.
        "interval_positions": 2,
    }
    (DATA_DIR / "glyph_templates.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"epiphonus template: {patch.shape[1]}x{patch.shape[0]} from "
          f"pair at x={cx:.0f} (lower {lower.position}, upper read {upper.position})")

    # A counter-template: a REGULAR podatus, from 16215's mi(fg). The
    # epiphonus template alone scores ~1.0 on regular podatus too, so
    # classification must be a competition between the two, exactly like the
    # C-vs-F clef. The chant's gold confirms x≈504 carries a plain (fg).
    counter_img = PROJECT_ROOT / "work" / "samples" / "eval" / "16215.png"
    gray2 = cv2.imread(str(counter_img), cv2.IMREAD_GRAYSCALE)
    binary2 = preprocess.sauvola_threshold(gray2)
    staves2, _ = preprocess.detect_staves(binary2)
    staff2 = staves2[0]
    sp2 = float(staff2.spacing)
    dets2 = sorted(
        notes_mod.detect_notes_on_staff(binary2, staff2, 0), key=lambda d: d.x
    )
    pair2 = None
    for a, b in zip(dets2, dets2[1:]):
        if abs(a.x - b.x) <= 0.45 * sp2 and 460 < a.x < 560:
            pair2 = (a, b) if a.y > b.y else (b, a)
            break
    if pair2 is None:
        print("counter-podatus pair not found; podatus template not built")
        return 1
    lo2, up2 = pair2
    cx2 = (lo2.x + up2.x) / 2.0
    px0, px1 = int(cx2 - 0.65 * sp2), int(cx2 + 0.65 * sp2)
    py0, py1 = int(up2.y - 0.75 * sp2), int(lo2.y + 0.75 * sp2)
    ink2 = (binary2 < 128).astype(np.uint8)
    band2 = strip_lines(ink2, binary2.shape[1])
    patch2 = band2[py0:py1, px0:px1] * 255
    scale2 = REF_SPACING / sp2
    patch2 = cv2.resize(patch2, None, fx=scale2, fy=scale2,
                        interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(DATA_DIR / "glyph_podatus.png"), patch2)
    print(f"podatus counter-template: {patch2.shape[1]}x{patch2.shape[0]} "
          f"from 16215 pair at x={cx2:.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

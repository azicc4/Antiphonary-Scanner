"""Verify stage 1 against synthetic pages with known ground truth.

Generates several degraded "photographs" whose true staff count, spacing and
rotation we know, runs the preprocessor over each, and checks that what came
back matches. This is the regression test for the geometry: if staff detection
breaks, chant segmentation silently produces nonsense, so it is worth catching
here rather than three stages later.

Usage:
    python scripts/verify_preprocess.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from pipeline import preprocess  # noqa: E402
from scripts import make_test_page  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK = PROJECT_ROOT / "work" / "verify_preprocess"

# (label, staves, skew degrees, perspective strength, keep page border)
CASES = [
    ("flat scan",            5, 0.0,  0.000, True),
    ("mild tilt",            6, -2.3, 0.018, True),
    ("strong tilt",          4, 4.1,  0.030, True),
    ("borderless crop",      6, -1.4, 0.000, False),
]


def build_case(label: str, staves: int, skew: float, persp: float, border: bool) -> tuple[Path, dict]:
    clean, lines = make_test_page.render_page(staves)
    photo = make_test_page.photograph(clean, skew, persp)

    if not border:
        # Crop away the background margin, so there is no page quadrilateral to
        # find. The preprocessor must then fall back to skew correction alone —
        # the common case when a photo is already cropped to the page.
        pad = 150
        photo = photo[pad:-pad, pad:-pad]

    slug = label.replace(" ", "_")
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"ar2_{abs(hash(label)) % 9000:04d}_{slug}.jpg"
    cv2.imwrite(str(path), photo)
    return path, {"staves": staves, "skew": skew, "lines": lines, "border": border}


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(f"    [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    for label, staves, skew, persp, border in CASES:
        print(f"\n{label}  (expect {staves} staves, skew {skew:+.1f}°"
              f"{', no border' if not border else ''})")
        photo, truth = build_case(label, staves, skew, persp, border)

        geom = preprocess.preprocess_page(photo, WORK / "out", debug=False)

        check(
            "staff count",
            len(geom.staves) == staves,
            f"detected {len(geom.staves)}",
        )

        check(
            "spacing normalised",
            abs(geom.line_spacing - preprocess.TARGET_LINE_SPACING) <= 1.5,
            f"{geom.line_spacing:.1f}px (target {preprocess.TARGET_LINE_SPACING:.0f})",
        )

        if geom.staves:
            regularity = min(s.confidence for s in geom.staves)
            check("staff line spacing regular", regularity >= 0.85,
                  f"min confidence {regularity:.2f}")

            # Staves should be evenly pitched down the page, since the fixture
            # draws them on a fixed block. A missed or spurious staff shows up
            # here even when the count happens to come out right.
            tops = np.array([s.top for s in geom.staves])
            if len(tops) > 2:
                pitches = np.diff(tops)
                spread = float(pitches.std() / max(pitches.mean(), 1e-6))
                check("staves evenly pitched", spread < 0.06, f"cv {spread:.3f}")

        # Residual skew: after correction the staff lines must be level. Measure
        # it directly off the output rather than trusting the reported angle,
        # since perspective correction can absorb part of the rotation.
        binary = cv2.imread(str(PROJECT_ROOT / geom.processed_path), cv2.IMREAD_GRAYSCALE)
        residual = preprocess.estimate_skew(binary, limit=3.0, step=0.1)
        check("output is level", abs(residual) <= 0.35, f"residual {residual:+.2f}°")

        if geom.warnings:
            for w in geom.warnings:
                print(f"      note: {w}")

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {', '.join(sorted(set(failures)))}")
        return 1
    print("all preprocessing checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

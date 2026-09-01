"""Generate a synthetic chant page and a degraded "photograph" of it.

The pipeline has to work on phone photos of a bound book — rotated, curved,
unevenly lit. Waiting for real photographs to find out whether staff detection
works would mean debugging two unknowns at once, so this renders a page whose
ground truth we know exactly (how many staves, at what spacing, rotated by how
much) and then degrades it the way a real photo is degraded.

It is a test fixture, not a facsimile: the neumes are plausible shapes in the
right places, not real notation. What it exercises is the geometry — which is
all stage 1 cares about.

Usage:
    python scripts/make_test_page.py                    # writes work/test/
    python scripts/make_test_page.py --staves 6 --skew 2.5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "work" / "test"

PAGE_W, PAGE_H = 1700, 2300
MARGIN_X, MARGIN_TOP = 190, 240
LINE_SPACING = 30          # ground-truth staff line spacing, in page pixels
STAFF_BLOCK = 210          # vertical pitch from one staff to the next
RNG = np.random.default_rng(20260728)


def render_page(n_staves: int) -> tuple[np.ndarray, list[float]]:
    """Draw a clean page. Returns the image and the true staff-line y positions."""
    page = np.full((PAGE_H, PAGE_W), 255, np.uint8)
    text_w = PAGE_W - 2 * MARGIN_X
    line_positions: list[float] = []

    for s in range(n_staves):
        top = MARGIN_TOP + s * STAFF_BLOCK

        # Four staff lines.
        for i in range(4):
            y = top + i * LINE_SPACING
            cv2.line(page, (MARGIN_X, y), (MARGIN_X + text_w, y), 0, 2)
            line_positions.append(float(y))

        # A clef at the left of the staff.
        cx = MARGIN_X + 14
        cv2.rectangle(page, (cx, top + 8), (cx + 16, top + 30), 0, -1)
        cv2.line(page, (cx + 8, top - 8), (cx + 8, top + 46), 0, 3)

        # Neumes: square blobs sitting on staff lines and in the spaces.
        x = MARGIN_X + 70
        while x < MARGIN_X + text_w - 60:
            step = int(RNG.integers(34, 64))
            degree = int(RNG.integers(0, 7))        # 0..6 → line/space positions
            y = top + 3 * LINE_SPACING - degree * (LINE_SPACING // 2)
            w = int(RNG.integers(16, 24))
            h = LINE_SPACING // 2 + 2
            cv2.rectangle(page, (x, y - h // 2), (x + w, y + h // 2), 0, -1)
            # Occasionally a two-note group, to break up the rhythm.
            if RNG.random() < 0.3:
                y2 = y - (LINE_SPACING // 2) * int(RNG.integers(1, 3))
                cv2.rectangle(page, (x, y2 - h // 2), (x + w, y2 + h // 2), 0, -1)
                cv2.line(page, (x, y2), (x, y), 0, 2)
            x += step + w

        # A lyric line under the staff — short dark runs, not real glyphs.
        ly = top + 3 * LINE_SPACING + 46
        x = MARGIN_X + 70
        while x < MARGIN_X + text_w - 60:
            wlen = int(RNG.integers(26, 70))
            cv2.rectangle(page, (x, ly - 9), (x + wlen, ly + 5), 0, -1)
            x += wlen + int(RNG.integers(14, 26))

        # Every third staff begins a new chant: a decorated initial in the
        # margin, which is the cue stage 2 uses to split chants.
        if s % 3 == 0:
            iy = top + LINE_SPACING
            cv2.rectangle(page, (MARGIN_X - 96, iy - 34), (MARGIN_X - 20, iy + 42), 0, 4)
            cv2.rectangle(page, (MARGIN_X - 84, iy - 22), (MARGIN_X - 32, iy + 30), 0, -1)

    return page, line_positions


def photograph(page: np.ndarray, skew: float, perspective: float) -> np.ndarray:
    """Degrade a clean page the way a handheld photo of a bound book would.

    Applied in the order a camera would impose them: the page is tilted and
    angled in space first, then lit unevenly, then sampled with sensor noise
    and JPEG loss.
    """
    h, w = page.shape

    # Sit the page on a darker background, so a page-boundary search has an
    # edge to find.
    pad = 110
    canvas = np.full((h + 2 * pad, w + 2 * pad), 168, np.uint8)
    canvas[pad:pad + h, pad:pad + w] = page
    h, w = canvas.shape

    # Perspective: the far edge of an open book is further from the lens.
    dx = perspective * w
    src = np.float32([[pad, pad], [w - pad, pad], [w - pad, h - pad], [pad, h - pad]])
    dst = np.float32([
        [pad + dx, pad + dx * 0.35],
        [w - pad - dx * 0.4, pad],
        [w - pad, h - pad - dx * 0.25],
        [pad + dx * 0.25, h - pad],
    ])
    canvas = cv2.warpPerspective(
        canvas, cv2.getPerspectiveTransform(src, dst), (w, h),
        flags=cv2.INTER_CUBIC, borderValue=168,
    )

    # Rotation.
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), skew, 1.0)
    canvas = cv2.warpAffine(
        canvas, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=168
    )

    # Uneven lighting: a bright spot off to one side, falling away toward the
    # gutter. This is what defeats a global threshold.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gradient = 1.0 - 0.42 * ((xx / w - 0.32) ** 2 + (yy / h - 0.42) ** 2) * 2.6
    canvas = np.clip(canvas.astype(np.float32) * np.clip(gradient, 0.45, 1.05), 0, 255)

    # Sensor noise, then JPEG.
    canvas = np.clip(canvas + RNG.normal(0, 5.0, canvas.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE) if ok else canvas


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staves", type=int, default=6)
    parser.add_argument("--skew", type=float, default=-2.3, help="degrees")
    parser.add_argument("--perspective", type=float, default=0.018)
    parser.add_argument("--book", default="ar2")
    parser.add_argument("--page", type=int, default=45)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    clean, lines = render_page(args.staves)
    photo = photograph(clean, args.skew, args.perspective)

    stem = f"{args.book}_{args.page:04d}"
    clean_path = args.out / f"{stem}_clean.png"
    photo_path = args.out / f"{stem}.jpg"
    cv2.imwrite(str(clean_path), clean)
    cv2.imwrite(str(photo_path), photo)

    truth = {
        "book": args.book,
        "page": args.page,
        "staves": args.staves,
        "line_spacing": LINE_SPACING,
        "staff_block": STAFF_BLOCK,
        "applied_skew_deg": args.skew,
        "applied_perspective": args.perspective,
        "chant_starts": list(range(0, args.staves, 3)),
        "staff_line_y": lines,
    }
    truth_path = args.out / f"{stem}_truth.json"
    truth_path.write_text(json.dumps(truth, indent=2), encoding="utf-8")

    print(f"clean page : {clean_path}")
    print(f"photograph : {photo_path}")
    print(f"ground truth: {truth_path}")
    print(
        f"  {args.staves} staves, spacing {LINE_SPACING}px, "
        f"skew {args.skew:+.2f}°, chants start at staves {truth['chant_starts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

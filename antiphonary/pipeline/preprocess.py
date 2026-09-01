"""Stage 1 — turn a photograph of a page into a clean, upright, scale-normalised
binary image plus the staff geometry everything downstream depends on.

The output contract is two files per page under ``work/pages/``:

    {book}_{page:04d}.png       deskewed, binarised, scale-normalised
    {book}_{page:04d}.json      staff-line geometry and the transform applied

Every later stage reads the JSON rather than re-deriving staff positions, so
segmentation and recognition stay consistent with the image they were computed
from.

Photographs of a bound book are not scans: the page is curved, lit unevenly,
and shot at an angle. The order of operations matters — perspective first (so
the staff lines become straight), then skew (so they become horizontal), then
binarisation (which needs the geometry settled), then scale normalisation
(which needs a reliable staff-spacing measurement).

Usage:
    python pipeline/preprocess.py photos/ar2_0045.jpg
    python pipeline/preprocess.py photos/            # whole directory
    python pipeline/preprocess.py photos/ --debug    # write intermediate images
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import store  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_PAGES = PROJECT_ROOT / "work" / "pages"

# Gregorian staves have four lines. Anything else in the projection profile is
# a text baseline, a rubric, or noise.
STAFF_LINES = 4

# After normalisation, one staff-line gap is this many pixels. Chosen so a
# four-line staff plus its lyric line lands around 200px tall — comfortably
# above the detail threshold for the vision model without inflating tokens.
TARGET_LINE_SPACING = 26.0

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class Staff:
    """One four-line staff system."""

    index: int
    line_y: list[float]          # the four line positions, top to bottom
    spacing: float               # mean gap between adjacent lines
    top: float                   # staff bounding box, excluding lyrics
    bottom: float
    confidence: float            # how regular the line spacing is, 0..1


@dataclass
class PageGeometry:
    """Everything stage 2 needs to know about a preprocessed page."""

    source_photo: str
    processed_path: str
    width: int
    height: int
    skew_deg: float
    scale: float
    warped: bool
    line_spacing: float
    staves: list[Staff] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        payload = asdict(self)
        return json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# Perspective
# ---------------------------------------------------------------------------


def find_page_quad(gray: np.ndarray) -> np.ndarray | None:
    """Locate the page as a four-cornered quadrilateral, or None.

    Returns None whenever the result would be untrustworthy — a page that
    fills the frame, a photo shot flat, or a contour that is not convincingly
    quadrilateral. Warping on a bad quad is far worse than not warping, since
    it bends the staff lines it is supposed to straighten.
    """
    h, w = gray.shape
    scale = 800.0 / max(h, w)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    frame_area = small.shape[0] * small.shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        # Too small to be the page; or so large it is the frame itself, in
        # which case there is no border to correct against.
        if area < 0.25 * frame_area or area > 0.98 * frame_area:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return (approx.reshape(4, 2) / scale).astype(np.float32)
    return None


def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order four corners as top-left, top-right, bottom-right, bottom-left."""
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    ordered[0] = pts[np.argmin(s)]   # top-left  has the smallest x+y
    ordered[2] = pts[np.argmax(s)]   # bottom-right the largest
    ordered[1] = pts[np.argmin(d)]   # top-right has the smallest y-x
    ordered[3] = pts[np.argmax(d)]
    return ordered


def warp_page(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Rectify the page to a front-on view."""
    tl, tr, br, bl = order_quad(quad)
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 50 or height < 50:
        return image

    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(order_quad(quad), dst)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_CUBIC)


# ---------------------------------------------------------------------------
# Skew
# ---------------------------------------------------------------------------


def estimate_skew(gray: np.ndarray, limit: float = 6.0, step: float = 0.1) -> float:
    """Find the rotation that makes the staff lines horizontal.

    Uses projection-profile variance rather than Hough: staff lines are long,
    parallel and evenly spaced, so the horizontal projection is sharply peaked
    exactly when they are level. Variance of that profile is therefore a clean
    objective with a single strong maximum, and unlike Hough it is not
    distracted by the text baselines or the page edge.
    """
    scale = 900.0 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = 255 - cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 12
    )

    h, w = ink.shape
    centre = (w / 2, h / 2)
    best_angle, best_score = 0.0, -1.0

    # Coarse pass, then refine around the winner — a full fine sweep over the
    # whole range costs far more rotations for the same answer.
    for angles in (
        np.arange(-limit, limit + 0.5, 0.5),
        None,  # filled in below
    ):
        if angles is None:
            angles = np.arange(best_angle - 0.5, best_angle + 0.5 + step, step)
        for angle in angles:
            matrix = cv2.getRotationMatrix2D(centre, float(angle), 1.0)
            rotated = cv2.warpAffine(
                ink, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
            )
            profile = rotated.sum(axis=1, dtype=np.float64)
            score = float(profile.var())
            if score > best_score:
                best_score, best_angle = score, float(angle)

    return best_angle


def rotate(image: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    if abs(angle) < 0.01:
        return image
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        image, matrix, (w, h), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=border,
    )


# ---------------------------------------------------------------------------
# Binarisation
# ---------------------------------------------------------------------------


# How wide the Sauvola window is, as a fraction of the page's width.
#
# It was a fixed 51 pixels, which is a scale assumption and the wrong one
# for half this project's material. The window has to be comfortably larger
# than the glyphs, or the local mean tracks the glyph itself and Sauvola
# hollows out the middle of a thick stroke. A GregoBase render is about
# 1290px wide with a 26px staff spacing, so 51px was two spacings and about
# right; an AR page is 4621px wide with a 102px spacing, where 51px is half
# a spacing and far too small.
#
# The staff spacing is not known yet at this point - it is measured from
# the binary image this produces - but it is close to a fixed fraction of
# the page width in both sources, about a forty-eighth. Two spacings is
# therefore a twenty-fourth of the width, which reproduces the old 51px on
# a render and gives an AR page the ~190px it wants.
SAUVOLA_WINDOW_RATIO = 1 / 24
SAUVOLA_WINDOW_MIN = 31


def sauvola_threshold(
    gray: np.ndarray, window: int | None = None, k: float = 0.25,
    r: float = 128.0
) -> np.ndarray:
    """Sauvola adaptive binarisation via integral images.

    Phone photos of a bound book are lit unevenly — one side of the gutter is
    always darker. A global threshold either drops the notation on the dark
    side or floods the light side with noise. Sauvola adapts to local mean and
    standard deviation, which handles that gradient while keeping thin staff
    lines intact (Otsu tends to erode them).

    Implemented directly rather than via cv2.ximgproc so the project needs only
    opencv-python, not opencv-contrib-python.

    Returns a binary image: 255 = paper, 0 = ink.
    """
    if window is None:
        window = max(SAUVOLA_WINDOW_MIN,
                     int(round(gray.shape[1] * SAUVOLA_WINDOW_RATIO)))
    if window % 2 == 0:
        window += 1
    img = gray.astype(np.float64)
    pad = window // 2
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)

    integral, integral_sq = cv2.integral2(padded)
    h, w = img.shape
    # Sums over each window, from the integral images.
    total = (
        integral[window:window + h, window:window + w]
        - integral[0:h, window:window + w]
        - integral[window:window + h, 0:w]
        + integral[0:h, 0:w]
    )
    total_sq = (
        integral_sq[window:window + h, window:window + w]
        - integral_sq[0:h, window:window + w]
        - integral_sq[window:window + h, 0:w]
        + integral_sq[0:h, 0:w]
    )

    area = float(window * window)
    mean = total / area
    variance = np.maximum(total_sq / area - mean * mean, 0.0)
    std = np.sqrt(variance)

    threshold = mean * (1.0 + k * (std / r - 1.0))
    return np.where(img > threshold, 255, 0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Staff detection
# ---------------------------------------------------------------------------


def _line_candidates(binary: np.ndarray) -> tuple[np.ndarray, float]:
    """Row-wise ink profile, emphasising long horizontal runs.

    Only reached when the strip tracker found nothing line-like at all, which
    on the pages measured so far means a blank page. It assumes the staff
    lines are level with the image rows; see tracked_lines for why that is
    not safe on a photograph of an open book.

    Opening with a wide horizontal kernel keeps staff lines and discards
    letters, neumes and the decorated initial — all of which are short in the
    horizontal direction relative to a staff line spanning the text block.
    """
    ink = (binary < 128).astype(np.uint8)
    width = ink.shape[1]

    # Bridge short breaks first. In an old printing the staff lines are thin
    # and come out of the scan dashed; opening straight away would delete
    # them, because a single gap inside the kernel span destroys the whole run.
    bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, width // 200), 1))
    bridged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, bridge)

    # A narrower kernel than the page: staves often occupy less than half the
    # width, and a kernel sized to the page would only find full-width rules.
    kernel_width = max(15, width // 25)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1))
    lines_only = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, kernel)

    profile = lines_only.sum(axis=1).astype(np.float64)
    return profile, float(width)


def _peaks(profile: np.ndarray, min_value: float) -> list[float]:
    """Centroid of each contiguous run above threshold.

    Staff lines are two to four pixels thick, so each produces a short run
    rather than a single row; the centroid gives sub-pixel placement.
    """
    above = profile >= min_value
    peaks: list[float] = []
    start: int | None = None
    for i, flag in enumerate(above):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            segment = profile[start:i]
            weights = segment.sum()
            if weights > 0:
                offset = float((np.arange(start, i) * segment).sum() / weights)
                peaks.append(offset)
            start = None
    if start is not None:
        segment = profile[start:]
        weights = segment.sum()
        if weights > 0:
            peaks.append(float((np.arange(start, len(profile)) * segment).sum() / weights))
    return peaks


# --- staff lines that are not horizontal ------------------------------------
#
# Everything above sums ink along image ROWS, which asks a page to be level.
# Pages rendered out of a PDF of photographs are not: the book is open and
# photographed at an angle, so the skew VARIES down the page. Measured on
# page 2 of AR I, the top staff slopes 60 pixels across the width and the
# bottom one 26 the other way, passing through level about two thirds of the
# way down. A single rotation cannot fix both.
#
# A line sloping 60 pixels is smeared over 60 rows, and a row profile sees a
# broad low hump rather than a line. That is why the staff spacing reported
# for those pages ranged from 15 to 124 pixels for one book, why pages of
# psalm text with no music on them reported staves at all, and why page 5
# came back with 652 notes when it has none.
#
# The fix is to stop assuming a global angle. Cut the page into vertical
# strips - inside a strip even a steep line is nearly flat - find the line
# rows in each, and link them across strips. Each line then carries its own
# slope, and nothing anywhere assumes they agree.

STRIP_COUNT = 20
STRIP_MIN_FILL = 0.45        # of a strip's width, for a row to be line-like
STRIP_MIN_SPAN = 0.55        # of the strips a line must appear in


def _ink_bounds(ink: np.ndarray, margin: float = 0.02) -> tuple[int, int]:
    """Left and right edges of the page's ink, so margins get no strips."""
    columns = ink.sum(axis=0).astype(float)
    if columns.max() <= 0:
        return 0, ink.shape[1]
    inked = np.nonzero(columns > 0.02 * columns.max())[0]
    if inked.size == 0:
        return 0, ink.shape[1]
    pad = int(margin * ink.shape[1])
    return max(0, int(inked[0]) - pad), min(ink.shape[1], int(inked[-1]) + pad)


def _strip_line_peaks(ink: np.ndarray, x0: int, x1: int) -> list:
    """Line-like rows within each vertical strip: [(x_centre, [(y, fill)])]."""
    strip_width = max(1, (x1 - x0) // STRIP_COUNT)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(15, strip_width // 3), 1))
    found = []
    for index in range(STRIP_COUNT):
        left = x0 + index * strip_width
        right = min(x1, left + strip_width)
        if right - left < 10:
            continue
        opened = cv2.morphologyEx(ink[:, left:right], cv2.MORPH_OPEN, kernel)
        profile = opened.sum(axis=1).astype(float)
        width = right - left
        peaks: list[tuple[float, float]] = []
        row = 0
        while row < len(profile):
            if profile[row] >= STRIP_MIN_FILL * width:
                end = row
                while end < len(profile) and profile[end] >= STRIP_MIN_FILL * width:
                    end += 1
                segment = profile[row:end]
                centre = float((np.arange(row, end) * segment).sum()
                               / segment.sum())
                peaks.append((centre, float(segment.max() / width)))
                row = end
            else:
                row += 1
        found.append(((left + right) / 2.0, peaks))
    return found


def _link_strip_peaks(strips: list, tolerance: float) -> list:
    """Chain each strip's peaks into whole lines, left to right.

    A chain predicts where it should appear in the next strip from its own
    slope so far, which is what lets it follow a line that is not level
    without being told the angle in advance.
    """
    chains: list[list[tuple[float, float, float]]] = []
    for x, peaks in strips:
        taken: set[int] = set()
        for chain in chains:
            last_x, last_y = chain[-1][0], chain[-1][1]
            if len(chain) >= 2:
                slope = ((chain[-1][1] - chain[-2][1])
                         / max(1e-6, chain[-1][0] - chain[-2][0]))
            else:
                slope = 0.0
            expected = last_y + slope * (x - last_x)
            best, best_gap = None, tolerance
            for k, (y, _fill) in enumerate(peaks):
                if k in taken:
                    continue
                gap = abs(y - expected)
                if gap < best_gap:
                    best, best_gap = k, gap
            if best is not None:
                taken.add(best)
                chain.append((x, peaks[best][0], peaks[best][1]))
        for k, (y, fill) in enumerate(peaks):
            if k not in taken:
                chains.append([(x, y, fill)])
    return chains


def tracked_lines(binary: np.ndarray) -> list[tuple[float, float, float, float]]:
    """(mean y, slope, span fraction, mean fill) for every long line found."""
    ink = (binary < 128).astype(np.uint8)
    height = ink.shape[0]
    x0, x1 = _ink_bounds(ink)
    strips = _strip_line_peaks(ink, x0, x1)
    if not strips:
        return []
    strip_width = (x1 - x0) / max(1, len(strips))
    chains = _link_strip_peaks(strips, tolerance=max(6.0, strip_width * 0.08))
    needed = max(3, int(STRIP_MIN_SPAN * len(strips)))
    lines = []
    for chain in chains:
        if len(chain) < needed:
            continue
        xs = np.array([p[0] for p in chain], dtype=float)
        ys = np.array([p[1] for p in chain], dtype=float)
        slope = float(np.polyfit(xs, ys, 1)[0])
        centre = float(ys.mean())
        # The frame's own edge is a perfect horizontal line across the whole
        # width, and it is not a staff line.
        if centre < 4 or centre > height - 5:
            continue
        lines.append((centre, slope, len(chain) / len(strips),
                      float(np.mean([p[2] for p in chain]))))
    lines.sort()
    return lines


# How far apart four lines' gaps may be and still be one staff, and how much
# bigger the gap on either side of them has to be.
#
# The isolation test is the one that matters, and it is what the row-profile
# path lacked. A staff is four evenly spaced lines with SPACE around them; a
# block of psalm text is twenty evenly spaced lines with no space anywhere.
# Trimming an over-long group to "the four most regular", which is what the
# old path did, turns every text block into a row of staves - and that is
# how a page with no music on it reported staves and 652 notes.
# Below this much correction, in pixels across the page, straightening is
# not worth the resample: the sample images are already level and a rewrite
# would only cost them a little sharpness.
STRAIGHTEN_MIN_SHIFT = 6.0


def straighten_page(gray: np.ndarray) -> tuple[np.ndarray, dict]:
    """Resample a photographed page so its staff lines run horizontally.

    Every stage after this one locates a note by comparing its row against
    four scalar line positions, which is only meaningful if the lines really
    are rows. On a photograph of an open book they are not, and worse, the
    error varies down the page: page 2 of AR I slopes 60 pixels across the
    width at the top and 26 the other way at the bottom. Against a staff
    spacing of 100 pixels that is up to a whole staff position of pitch
    error, and it is worst at the ends of a line where there is most music.

    The correction is a shear whose amount varies with height, because that
    is what the measurements show the distortion to be: each line is
    straight, and the slope changes smoothly from top to bottom. Fit slope
    against height over every tracked line, then sample each output row from
    the correspondingly sheared input row.

    Returns the image and a description of what was done, so a caller can
    say so rather than silently altering the page.
    """
    lines = tracked_lines(sauvola_threshold(gray))
    height, width = gray.shape[:2]
    if len(lines) < 6:
        return gray, {"applied": False,
                      "reason": f"only {len(lines)} lines to measure"}

    ys = np.array([line[0] for line in lines], dtype=float)
    slopes = np.array([line[1] for line in lines], dtype=float)
    gradient, intercept = np.polyfit(ys, slopes, 1)
    worst = float(np.abs(intercept + gradient * ys).max() * width)
    if worst < STRAIGHTEN_MIN_SHIFT:
        return gray, {"applied": False, "reason": "already level",
                      "worst_px": worst}

    centre = width / 2.0
    columns = np.arange(width, dtype=np.float32)
    rows = np.arange(height, dtype=np.float32)
    shear = (intercept + gradient * rows).astype(np.float32)[:, None]
    map_y = (rows[:, None] + shear * (columns[None, :] - centre)).astype(np.float32)
    map_x = np.repeat(columns[None, :], height, axis=0)
    fixed = cv2.remap(gray, map_x, map_y, interpolation=cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)
    return fixed, {
        "applied": True,
        "lines": len(lines),
        "top_px": float((intercept + gradient * ys.min()) * width),
        "bottom_px": float((intercept + gradient * ys.max()) * width),
        "worst_px": worst,
    }


STAFF_GAP_TOLERANCE = 1.35     # widest gap over narrowest, within a staff
#
# Isolation is deliberately modest. A staff's lyric line sits close beneath
# it - on the synthetic pages the four lines are 26px apart and the lyrics
# 38px below the last, a ratio of only 1.46 - so demanding a wide margin
# throws away real staves; 1.6 rejected three of four on the strong-tilt
# case. A text block, which is what this has to reject, has gaps that are
# all THE SAME, a ratio of 1.0, so there is plenty of room between the two.
STAFF_ISOLATION = 1.25         # gap outside a staff over gap inside it

# The smallest a staff's line spacing can plausibly be, as a fraction of the
# page height. Four lines that pass every other test but sit a few hundredth
# of the page apart are lines of text, not a staff.
#
# The books measured sit between a twenty-sixth of the page height (the
# cropped sample images, spacing 34 on 900 pixels) and a seventieth (the
# full pages out of the PDF, spacing 130 on 9,000). Page 16 reported staves
# at a three-hundred-and-seventy-fourth, which is a justified block of psalm
# text whose lines happen to be evenly spaced. The floor is set well below
# anything real so it only catches that.
STAFF_MIN_SPACING_FRACTION = 1 / 250


# How near twice the neighbouring spacing a gap must be before it is read as
# a staff line the tracker missed, and how far a neighbour may itself vary.
DROPPED_LINE_TOLERANCE = 0.20
DROPPED_LINE_NEIGHBOUR = 0.75
# How much ink a proposed line must show, against what its neighbours show.
DROPPED_LINE_INK = 0.5
DROPPED_LINE_BAND = 0.08          # half-height of the test band, in spacings


def _line_coverage(ink, y: float, spacing: float, x0: int, x1: int) -> float:
    """Fraction of columns carrying ink in a thin band at this y."""
    half = max(2, int(round(spacing * DROPPED_LINE_BAND)))
    low, high = max(0, int(y) - half), min(ink.shape[0], int(y) + half + 1)
    if low >= high or x1 <= x0:
        return 0.0
    return float(ink[low:high, x0:x1].max(axis=0).mean())


def _fill_dropped_lines(lines, ink=None):
    """Put back a staff line the tracker did not find.

    A chant staff has four lines at one even spacing, so inside a staff a
    gap of twice that spacing is not a wider gap - it is a line that was
    not tracked. `_staves_from_tracked` wants four CONSECUTIVE tracked
    lines, so one faint line costs the whole staff, and every note on it.

    Page 13 of AR I is the case that found this. It carries three staves
    and the tracker returned eleven lines: staff 2 complete, and staves 1
    and 3 missing one interior line each, showing up as gaps of 254 and 251
    against their neighbours' 127 and 126. Only the middle staff was read,
    so two thirds of the page's music was never looked at.

    Arithmetic alone cannot decide this, and getting it wrong costs a staff
    rather than saving one. Pages 2 and 22 are the counter-examples: each
    carries a stray rule above its first staff, 187px above on a 100px
    staff and 277px above on a 133px one. Both are near enough to twice the
    spacing to pass any tolerance worth having, and inserting a line there
    halves the blank space above the staff, so the isolation test in
    `_staves_from_tracked` then rejects the staff that was being read
    correctly before.

    So the arithmetic only proposes, and the image decides. The tracker
    misses a line because it is faint, not because it is absent, so there
    is ink at the place a real one belongs and none where there is only
    margin. Coverage - the fraction of columns carrying ink in a thin band
    at that y - separates the two cleanly: measured, the two real lines on
    page 13 score 1.01 and 1.02 of what their neighbours score, and the
    phantoms on pages 2 and 22 score 0.01 and 0.10.

    The inserted line takes its slope, span and fill from the neighbours it
    sits between, since nothing measured it.
    """
    if len(lines) < 2 or ink is None:
        return lines
    x0, x1 = _ink_bounds(ink)
    out = [lines[0]]
    gaps = [lines[i + 1][0] - lines[i][0] for i in range(len(lines) - 1)]
    for i, gap in enumerate(gaps):
        nearby = [g for j, g in enumerate(gaps)
                  if abs(j - i) == 1 and 0 < g < DROPPED_LINE_NEIGHBOUR * gap]
        if nearby:
            spacing = sum(nearby) / len(nearby)
            if abs(gap - 2.0 * spacing) <= DROPPED_LINE_TOLERANCE * spacing:
                before, after = lines[i], lines[i + 1]
                middle = before[0] + gap / 2.0
                here = _line_coverage(ink, middle, spacing, x0, x1)
                around = (_line_coverage(ink, before[0], spacing, x0, x1)
                          + _line_coverage(ink, after[0], spacing, x0, x1)) / 2.0
                if around > 0 and here >= DROPPED_LINE_INK * around:
                    out.append((middle,
                                (before[1] + after[1]) / 2.0,
                                (before[2] + after[2]) / 2.0,
                                (before[3] + after[3]) / 2.0))
        out.append(lines[i + 1])
    return out


def _staves_from_tracked(lines, warnings: list[str],
                         page_height: int = 0, ink=None) -> list[Staff]:
    """Group tracked lines into staves: four even gaps, with space around."""
    lines = _fill_dropped_lines(lines, ink)
    if len(lines) < STAFF_LINES:
        return []
    floor = page_height * STAFF_MIN_SPACING_FRACTION if page_height else 0.0
    ys = [line[0] for line in lines]
    gaps = np.diff(ys)

    staves: list[Staff] = []
    index = 0
    while index + STAFF_LINES - 1 < len(ys):
        inner = gaps[index:index + STAFF_LINES - 1]
        if inner.min() <= 0 or inner.max() > STAFF_GAP_TOLERANCE * inner.min():
            index += 1
            continue
        spacing = float(inner.mean())
        if spacing < floor:
            index += 1
            continue

        # Space above and below. A staff at the page edge has nothing on that
        # side, which counts as isolated.
        before = gaps[index - 1] if index > 0 else float("inf")
        after = (gaps[index + STAFF_LINES - 1]
                 if index + STAFF_LINES - 1 < len(gaps) else float("inf"))
        if (before < STAFF_ISOLATION * spacing
                or after < STAFF_ISOLATION * spacing):
            index += 1
            continue

        group = ys[index:index + STAFF_LINES]
        regularity = 1.0 - min(1.0, float(inner.std()) / max(spacing, 1e-6))
        staves.append(Staff(
            index=len(staves),
            line_y=[float(y) for y in group],
            spacing=spacing,
            top=float(group[0] - spacing),
            bottom=float(group[-1] + spacing),
            confidence=regularity,
        ))
        index += STAFF_LINES

    if staves:
        # A page's staves are all the same size; one that is not is a
        # coincidence of text lines rather than a staff.
        median = float(np.median([s.spacing for s in staves]))
        kept = [s for s in staves
                if 0.7 * median <= s.spacing <= 1.4 * median]
        if len(kept) != len(staves):
            warnings.append(
                f"dropped {len(staves) - len(kept)} line group(s) whose "
                f"spacing did not match the page's staves")
        staves = [Staff(index=i, line_y=s.line_y, spacing=s.spacing,
                        top=s.top, bottom=s.bottom, confidence=s.confidence)
                  for i, s in enumerate(kept)]
    return staves


def detect_staves(binary: np.ndarray) -> tuple[list[Staff], list[str]]:
    """Group detected horizontal lines into four-line staves.

    Returns the staves and any warnings worth surfacing — a page where line
    grouping is uncertain is exactly the page a human should look at, so we
    record the doubt rather than silently discarding it.
    """
    warnings: list[str] = []

    # The tracker decides, including when it decides there is nothing here.
    #
    # It is the only one of the two that works on a page whose lines are not
    # level, and it handled all 194 pages of the sample sets without the row
    # profile below being reached once. Where the two differ is on pages of
    # psalm text: the tracker finds no four evenly spaced lines with space
    # around them and says so, while the row profile trims a text block down
    # to "the four most regular" lines and reports staves that are not there.
    # Page 5 of AR I has no music on it at all and was read as 3 staves and
    # 652 notes that way.
    #
    # So an empty answer from the tracker is an answer, not a reason to ask
    # something less careful.
    lines = tracked_lines(binary)
    staves = _staves_from_tracked(lines, warnings,
                                  page_height=binary.shape[0],
                                  ink=(binary < 128).astype(np.uint8))
    if staves:
        return staves, warnings

    # No staves, and that is the answer. Falling through to the row profile
    # here was measured to be worse than saying so: on page 16, which is
    # psalm text, the tracker finds nothing line-like and the row profile
    # duly reports two staves a twenty-fifth of a spacing apart. Every page
    # of the 194 in the sample sets is handled by the tracker, so the older
    # path was only ever reached where it was wrong.
    warnings.append(
        f"no staves on this page: {len(lines)} horizontal line(s) found, "
        "none forming four evenly spaced lines with space around them")
    return [], warnings


def _detect_staves_by_row_profile(
        binary: np.ndarray) -> tuple[list[Staff], list[str]]:
    """The original level-page detector, kept for reference and comparison.

    Superseded by tracked_lines: it sums ink along image rows, so it needs
    the staff lines to be parallel to them, which a photograph of an open
    book does not provide.
    """
    warnings: list[str] = []
    profile, width = _line_candidates(binary)
    if profile.max() <= 0:
        return [], ["no horizontal lines detected"]

    # How much of the page a staff spans varies a lot: a full-width antiphonale
    # staff, or a short system indented in the middle of a smaller book. So the
    # threshold is taken relative to the strongest line found on this page as
    # well as to the page width, and the weaker of the two applies.
    min_value = min(0.35 * width, 0.30 * float(profile.max()))
    min_value = max(min_value, 0.10 * width)
    candidates = _peaks(profile, min_value=min_value)
    if len(candidates) < STAFF_LINES:
        return [], [f"only {len(candidates)} staff-line candidates found"]

    gaps = np.diff(candidates)
    if len(gaps) == 0:
        return [], ["insufficient line candidates to measure spacing"]
    intra = float(np.median(gaps))

    # Split into groups wherever the gap jumps well above the typical
    # line-to-line spacing — that jump is the space between staves.
    groups: list[list[float]] = [[candidates[0]]]
    for prev_gap, y in zip(gaps, candidates[1:]):
        if prev_gap > 1.8 * intra:
            groups.append([y])
        else:
            groups[-1].append(y)

    staves: list[Staff] = []
    for group in groups:
        if len(group) < STAFF_LINES:
            continue
        if len(group) > STAFF_LINES:
            # More than four lines usually means a text baseline was picked up
            # with the staff. Keep the four most evenly spaced consecutive
            # lines and note it.
            group = _best_four(group)
            warnings.append(
                f"staff near y={group[0]:.0f} had extra line candidates; "
                "kept the four most regular"
            )
        spacings = np.diff(group)
        mean_spacing = float(spacings.mean())
        # Regularity of spacing is the honest confidence signal here: real
        # staff lines are evenly spaced, spurious groupings are not.
        regularity = 1.0 - min(1.0, float(spacings.std()) / max(mean_spacing, 1e-6))
        staves.append(
            Staff(
                index=len(staves),
                line_y=[float(y) for y in group],
                spacing=mean_spacing,
                top=float(group[0] - mean_spacing),
                bottom=float(group[-1] + mean_spacing),
                confidence=round(max(0.0, min(1.0, regularity)), 3),
            )
        )

    if not staves:
        warnings.append("line candidates found but none grouped into a 4-line staff")
    return staves, warnings


def _best_four(group: Sequence[float]) -> list[float]:
    """Pick the four consecutive lines with the most uniform spacing."""
    best, best_score = list(group[:STAFF_LINES]), float("inf")
    for i in range(len(group) - STAFF_LINES + 1):
        window = list(group[i:i + STAFF_LINES])
        score = float(np.std(np.diff(window)))
        if score < best_score:
            best, best_score = window, score
    return best


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


PAGE_NAME_RE = re.compile(r"^(?P<book>ar1|ar2)[_-]?(?P<page>\d{1,4})", re.IGNORECASE)


def parse_page_name(path: Path) -> tuple[str, int] | None:
    """Derive (book, printed page number) from a filename like ``ar2_0045.jpg``."""
    match = PAGE_NAME_RE.match(path.stem)
    if not match:
        return None
    return match.group("book").lower(), int(match.group("page"))


def preprocess_page(
    photo: Path,
    out_dir: Path = WORK_PAGES,
    debug: bool = False,
) -> PageGeometry:
    """Run the full stage-1 chain on one photograph."""
    image = cv2.imread(str(photo), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not read image: {photo}")

    warnings: list[str] = []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 1. Perspective — straighten the staff lines before trying to level them.
    quad = find_page_quad(gray)
    warped = quad is not None
    if warped:
        gray = cv2.cvtColor(warp_page(image, quad), cv2.COLOR_BGR2GRAY)
    else:
        warnings.append("no page quadrilateral found; skipped perspective correction")

    # 2. Skew.
    skew = estimate_skew(gray)
    gray = rotate(gray, skew)

    # 3. Binarise.
    binary = sauvola_threshold(gray)

    # 4. Measure staff spacing, then normalise scale so downstream thresholds
    #    (and the model's sense of neume size) mean the same thing on every page.
    staves, staff_warnings = detect_staves(binary)
    warnings.extend(staff_warnings)

    scale = 1.0
    if staves:
        measured = float(np.median([s.spacing for s in staves]))
        if measured > 1.0:
            scale = TARGET_LINE_SPACING / measured
        if not 0.2 <= scale <= 5.0:
            warnings.append(f"implausible scale factor {scale:.2f}; left unscaled")
            scale = 1.0

    if abs(scale - 1.0) > 0.01:
        interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interp)
        binary = sauvola_threshold(gray)
        staves, staff_warnings = detect_staves(binary)
        warnings.extend(w for w in staff_warnings if w not in warnings)

    if not staves:
        warnings.append("no staves detected — segmentation will not run on this page")

    out_dir.mkdir(parents=True, exist_ok=True)
    parsed = parse_page_name(photo)
    stem = f"{parsed[0]}_{parsed[1]:04d}" if parsed else photo.stem
    processed_path = out_dir / f"{stem}.png"
    cv2.imwrite(str(processed_path), binary)

    if debug:
        cv2.imwrite(str(out_dir / f"{stem}_gray.png"), gray)
        cv2.imwrite(str(out_dir / f"{stem}_staves.png"), _debug_overlay(binary, staves))

    geometry = PageGeometry(
        source_photo=_rel(photo),
        processed_path=_rel(processed_path),
        width=int(binary.shape[1]),
        height=int(binary.shape[0]),
        skew_deg=round(skew, 3),
        scale=round(scale, 4),
        warped=warped,
        line_spacing=round(
            float(np.median([s.spacing for s in staves])) if staves else 0.0, 2
        ),
        staves=staves,
        warnings=warnings,
    )
    (out_dir / f"{stem}.json").write_text(geometry.to_json(), encoding="utf-8")
    return geometry


def _debug_overlay(binary: np.ndarray, staves: Iterable[Staff]) -> np.ndarray:
    canvas = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    for staff in staves:
        for y in staff.line_y:
            cv2.line(canvas, (0, int(y)), (canvas.shape[1], int(y)), (0, 0, 255), 1)
        cv2.rectangle(
            canvas, (0, int(staff.top)), (canvas.shape[1] - 1, int(staff.bottom)),
            (0, 180, 0), 2,
        )
    return canvas


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def record_page(geometry: PageGeometry, photo: Path) -> None:
    """Register the page in the database, if its filename identifies it."""
    parsed = parse_page_name(photo)
    if parsed is None:
        return
    book, page_number = parsed
    with store.session() as conn:
        store.upsert_page(
            conn,
            book_slug=book,
            page_number=page_number,
            source_photo=geometry.source_photo,
            processed_path=geometry.processed_path,
            staff={
                "line_spacing": geometry.line_spacing,
                "skew_deg": geometry.skew_deg,
                "scale": geometry.scale,
                "warped": geometry.warped,
                "staves": [asdict(s) for s in geometry.staves],
                "warnings": geometry.warnings,
            },
        )


def iter_photos(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(
        p for p in target.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="a photo, or a directory of photos")
    parser.add_argument("--out", type=Path, default=WORK_PAGES)
    parser.add_argument("--debug", action="store_true", help="write overlay images")
    parser.add_argument(
        "--no-db", action="store_true", help="skip registering pages in the database"
    )
    args = parser.parse_args(argv)

    photos = iter_photos(args.target)
    if not photos:
        print(f"no images found under {args.target}")
        return 1

    failures = 0
    for photo in photos:
        try:
            geometry = preprocess_page(photo, args.out, debug=args.debug)
        except Exception as exc:  # keep going; one bad photo should not stop a batch
            print(f"{photo.name}: FAILED — {exc}")
            failures += 1
            continue

        if not args.no_db:
            record_page(geometry, photo)

        print(
            f"{photo.name}: {len(geometry.staves)} staves, "
            f"skew {geometry.skew_deg:+.2f}°, scale {geometry.scale:.2f}, "
            f"spacing {geometry.line_spacing:.1f}px"
            + (" [warped]" if geometry.warped else "")
        )
        for warning in geometry.warnings:
            print(f"    warning: {warning}")

    print(f"\n{len(photos) - failures}/{len(photos)} pages preprocessed → {args.out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

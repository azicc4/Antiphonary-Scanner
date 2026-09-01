"""Recognise what KIND of note a head is: its shape, and whether it has a stem.

Square notation writes more than squares and diamonds. A quilisma has a
sawtooth edge, an oriscus a wavy hook, a cavum is hollow, a stropha is a
comma; and any square may carry a descending stem, which makes it a virga.
The pitch is the same either way, but the note is not, so a transcription
that reports every head as `punctum` is wrong about most of the notation
even when every pitch is right.

Two questions, deliberately kept apart:

  SHAPE — what the head itself looks like. Lives in a small box on the head.
  STEM  — whether a tail descends on the right. Lives in a strip below it.

Answering them with one window made each answer worse: the stem's pixels
blur the shape decision and the head's blur the stem decision. Separate
windows, separate exemplars.

Both are answered by nearest-neighbour matching against labelled exemplars
cut from GregoBase renderings, whose gold GABC says what each head is. This
is the same approach that settled the clefs (14/14) and the decorated
initials (14/14), and for the same reason: these are *rendered glyphs* from
one font, so the ink is genuinely repeatable. Hand-tuned geometry was tried
first and topped out at 71% precision on the virga; measured leave-one-
chant-out, matching reaches the figures recorded in the data file.

Two details carry most of the accuracy, both learned by measurement:

  REGISTRATION. Patches are cut at the head's own ink centroid, not at the
  detector's reported centre. The detector's centroid sits differently on
  an oriscus than on a square, and averaging misregistered patches blurs
  away the very detail that identifies them. Re-centring lifted the oriscus
  from 39% to 89% F1 and the virga from 52% to 77%.

  PRIOR. The corpus is 87% plain punctum. A flat argmax over seven classes
  lets the six rare templates collectively steal 40% of the puncta, so
  precision collapses even when recall looks fine. Rare kinds must beat
  punctum outright on its own exemplars, and the classifier reports its
  confidence so callers can stay conservative.

Templates are built by scripts/build_note_templates.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
TEMPLATE_IMAGE = DATA_DIR / "note_exemplars.png"
TEMPLATE_META = DATA_DIR / "note_exemplars.json"

# Templates live at this staff spacing; every patch is scaled to it.
REF_SPACING = 32.0

# Windows around the head centre, in staff spacings: (left, right, up, down).
HEAD_WINDOW = (0.50, 0.50, 0.45, 0.45)
STEM_WINDOW = (0.10, 0.95, 0.20, 1.70)

# The shape a head is assumed to be when nothing else clearly wins.
DEFAULT_SHAPE = "punctum"

# How far the virga exemplars must beat the plain ones before a stem is
# believed. Zero - "any margin at all" - was the first attempt and reads
# stems that are not there: it measured 65.6% precision, and a false virga
# writes a `v` the page does not carry. Fitted by
# scripts/build_note_templates.py against the gold virga labels.
STEM_MARGIN_MIN = 0.0

# Kinds this module can report. Order is documentation, not precedence.
SHAPE_KINDS = (
    "punctum", "inclinatum", "quilisma", "oriscus",
    "stropha", "cavum", "liquescent",
)


@dataclass
class NoteKind:
    """What one head was read as, and how sure the reading is."""
    shape: str                  # one of SHAPE_KINDS
    stem: bool                  # a descending tail on the right (virga)
    shape_score: float          # best correlation for the winning shape
    shape_margin: float         # how far it beat the runner-up
    stem_margin: float          # virga exemplars minus plain exemplars

    @property
    def name(self) -> str:
        """The printed name of this note, stem included."""
        if self.shape == "punctum" and self.stem:
            return "virga"
        return self.shape

    @property
    def confident(self) -> bool:
        return self.shape_margin >= 0.02


_library: dict | None = None


def _load() -> dict | None:
    """Load the exemplar library, or None when it has not been built."""
    global _library
    if _library is not None:
        return _library or None
    if not (TEMPLATE_IMAGE.exists() and TEMPLATE_META.exists()):
        _library = {}
        return None

    meta = json.loads(TEMPLATE_META.read_text(encoding="utf-8"))
    sheet = cv2.imread(str(TEMPLATE_IMAGE), cv2.IMREAD_GRAYSCALE)
    if sheet is None:
        _library = {}
        return None

    head_w, head_h = meta["head_size"]
    stem_w, stem_h = meta["stem_size"]

    def rows_from(block: dict, w: int, h: int) -> np.ndarray:
        y0 = block["row"]
        n = block["count"]
        out = np.empty((n, w * h), np.float32)
        for i in range(n):
            patch = sheet[y0 + i * h:y0 + (i + 1) * h, 0:w].astype(np.float32)
            v = patch.ravel()
            v = v - v.mean()
            norm = np.linalg.norm(v)
            out[i] = v / norm if norm else v
        return out

    _library = {
        "head": {k: rows_from(b, head_w, head_h) for k, b in meta["head"].items()},
        "stem": {k: rows_from(b, stem_w, stem_h) for k, b in meta["stem"].items()},
        "head_size": (head_w, head_h),
        "stem_size": (stem_w, stem_h),
        "measured": meta.get("measured", {}),
        "stem_threshold": float(meta.get("stem_threshold", STEM_MARGIN_MIN)),
    }
    return _library


def available() -> bool:
    """True when a template library is present and usable."""
    return _load() is not None


def strip_lines(binary: np.ndarray) -> np.ndarray:
    """Ink with the staff lines removed, vertical strokes healed.

    Staff lines cross a head differently depending on its pitch — through
    the middle on a line, above and below in a space — so leaving them in
    makes the same glyph correlate differently at different pitches. The
    heal step matters as much as the removal: without it, a virga's stem is
    cut wherever a line crossed it, which is precisely the ink that
    identifies it.
    """
    ink = (binary < 128).astype(np.uint8) * 255
    width = binary.shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, width // 25), 1))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    out = cv2.subtract(ink, lines)
    heal = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, heal)


def ink_centre(band: np.ndarray, x: float, y: float, spacing: float) -> tuple[float, float]:
    """The head's own ink centroid — a more stable anchor than the detection."""
    r = int(round(0.45 * spacing))
    x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
    x1 = min(band.shape[1], int(x) + r)
    y1 = min(band.shape[0], int(y) + r)
    window = band[y0:y1, x0:x1] > 0
    if not window.any():
        return x, y
    ys, xs = np.nonzero(window)
    return x0 + float(xs.mean()), y0 + float(ys.mean())


def patch_vector(
    band: np.ndarray, x: float, y: float, spacing: float,
    window: tuple[float, float, float, float], size: tuple[int, int],
) -> np.ndarray | None:
    """One normalised patch, ready to correlate against the exemplars."""
    left, right, up, down = window
    x0, x1 = int(round(x - left * spacing)), int(round(x + right * spacing))
    y0, y1 = int(round(y - up * spacing)), int(round(y + down * spacing))
    if x0 < 0 or y0 < 0 or x1 >= band.shape[1] or y1 >= band.shape[0]:
        return None
    crop = band[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    resized = cv2.resize(crop.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    v = resized.ravel()
    v = v - v.mean()
    norm = np.linalg.norm(v)
    return v / norm if norm else v


def classify(
    band: np.ndarray, x: float, y: float, spacing: float
) -> NoteKind | None:
    """Read one head's kind. `band` must come from strip_lines.

    Returns None when no library is built, so callers can fall back to the
    geometric square/diamond test rather than silently reporting punctum.
    """
    library = _load()
    if library is None:
        return None

    cx, cy = ink_centre(band, x, y, spacing)
    head = patch_vector(band, cx, cy, spacing, HEAD_WINDOW, library["head_size"])
    stem = patch_vector(band, cx, cy, spacing, STEM_WINDOW, library["stem_size"])
    if head is None:
        return None

    scores = {
        kind: float((exemplars @ head).max())
        for kind, exemplars in library["head"].items()
        if len(exemplars)
    }
    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    shape, best = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else best

    stem_margin = 0.0
    if stem is not None and "virga" in library["stem"] and "plain" in library["stem"]:
        stem_margin = float(
            (library["stem"]["virga"] @ stem).max()
            - (library["stem"]["plain"] @ stem).max()
        )

    return NoteKind(
        shape=shape,
        # A stem only makes sense on a square head. A diamond with a tail is
        # a misread, not a virga: the climacus has no stemmed member.
        stem=stem_margin > _stem_threshold() and shape in ("punctum", "cavum"),
        shape_score=best,
        shape_margin=best - runner_up,
        stem_margin=stem_margin,
    )


def _stem_threshold() -> float:
    """The fitted stem margin, or the module default if none was stored."""
    library = _load()
    if library and "stem_threshold" in library:
        return float(library["stem_threshold"])
    return STEM_MARGIN_MIN


def gabc_suffix(kind: NoteKind) -> str:
    """The GABC modifier this kind adds after the position letter.

    The inclinatum is absent because it is written by upper-casing the
    position letter, not by a suffix — see ReadNote.gabc_letter.
    """
    if kind.shape == "quilisma":
        return "w"
    if kind.shape == "oriscus":
        return "o"
    if kind.shape == "stropha":
        return "s"
    if kind.shape == "cavum":
        return "r"
    if kind.stem:
        return "v"
    return ""

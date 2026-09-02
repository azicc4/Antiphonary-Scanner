"""Read the lyric lines under each staff and align syllables to notes.

Uses the OCR engine built into Windows (via winocr) — no cloud call, no
model download. Its English pack mangles some accented Latin (ó comes back
as 6, í as f), which matters less than it seems: alignment runs on folded
text and the common confusions are mapped back before display. The user
corrects the rest in the editor; what must be right is *which syllable owns
which notes*, and that is a geometry problem.

Alignment rule, per staff: each syllable owns the neume columns whose x
falls within its span, extended rightward until the next syllable starts —
that is what a melisma is. Columns before the first syllable (the intonation
of a continued line) attach to the first syllable. Syllables with no column
of their own share the previous column's last note (recitation).
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import lexicon  # noqa: E402

# Confusions the English OCR pack produces on Latin chant text. Applied only
# inside alphabetic words, so real digits (page numbers, psalm refs) survive.
# The umlaut/ring forms are what the engine makes of acute accents it has no
# Latin model for: å is á, ü is ú, ö is ó.
CONFUSIONS = str.maketrans({
    "6": "ó", "0": "o", "1": "l", "5": "s", "£": "L",
    "å": "á", "ä": "á", "ü": "ú", "ö": "ó", "ë": "é", "ï": "í",
    # Latin liturgical books mark the stressed syllable with an acute and
    # never use a circumflex, so this direction is always the right one.
    "â": "á", "ê": "é", "î": "í", "ô": "ó", "û": "ú",
})

# Which OCR model reads the lyrics. There is no Latin model - Windows does
# not ship one - so the question is which of the languages it does ship
# comes closest, and the answer measured out as "none of them".
#
# Italian looked the obvious candidate: it shares Latin's alphabet and
# syllable shapes, where the English model turns `fecimus` into `iecimus`
# and `princí-` into `princf-`. Installed (`Language.OCR~~~it-IT`) and
# measured on the corpus, benchmark and AR pages, both ways round:
#
#   as the only model   syllables found 93.5% -> 92.3%, corpus 86.4% ->
#                       85.4%, benchmark 88.2% -> 87.3%, PDF 86.0% -> 85.9%
#   merged with en-US   corpus 86.4%, benchmark 88.2%, PDF 86.0% - every
#                       figure identical, for twice the OCR time
#
# It resolves letters better where it reads a word at all and finds fewer
# words, and the words it does add sit on top of ones English already
# found. Do not reach for another language pack without evidence that it
# fixes the FINDING of words; better letters on their own change nothing.
_LANG_PREFERENCE = ("la", "en-US", "en")


@dataclass
class Word:
    text: str
    x: float
    y: float
    w: float
    h: float
    # The printed pieces this word was rebuilt from, as (text, x, w), when
    # mend_words joined more than one. Empty means the page printed it whole.
    # Kept because the gap between two pieces is real: laying a word's
    # syllables across the combined box in proportion to their letters puts
    # syllables in the white space between the pieces, and a syllable in the
    # wrong place claims the wrong notes.
    fragments: tuple = ()


@dataclass
class Syllable:
    text: str
    x0: float
    x1: float
    y: float
    word_final: bool     # last syllable of its word (controls spacing in GABC)


@dataclass
class LyricLine:
    y: float
    words: list[Word] = field(default_factory=list)


def _ocr_engine_lang():
    import winrt.windows.globalization as glob
    from winrt.windows.media.ocr import OcrEngine

    for tag in _LANG_PREFERENCE:
        try:
            language = glob.Language(tag)
        except Exception:
            continue
        if OcrEngine.is_language_supported(language):
            return tag
    return None


def available() -> bool:
    try:
        return _ocr_engine_lang() is not None
    except Exception:
        return False


# Read the page once whole, then once more band by band.
#
# Windows OCR does layout analysis before it reads, and a page of chant -
# staves of square notes with text threaded between them - gives it the
# wrong idea about where the lines of text are. Handed a single strip of
# text it has nothing to get wrong. Measured on chant 4308 the whole page
# returned `telnplo`, `Silne-`, `Ala-ri-`, `e-rtun`, `Ie-stun`, and never
# saw `pit`, `um` or `alle-lu-ia.` at all; the same page read band by band
# gives `templo`, `Sime-`, `Ma-rf-`, `e-rum`, `Ie-sum` and finds all three
# of the missing words - a quarter of that chant's last line.
#
# Both passes are kept because they miss different things: the band pass
# in turn drops the `E u o u a e` differentia that the whole page reads.
# Where the two saw the same ink the band reading wins, being the more
# reliable; where only the page saw something, it is taken as it stands.
USE_BAND_OCR = True

# How tall a lyric band is enlarged to before OCR, and the most it may be
# enlarged. Windows OCR has no Latin model and is tuned for screen text, so
# it reads small type poorly; a GregoBase render gives a band of about 60px
# holding text some 15px tall.
OCR_BAND_TARGET_HEIGHT = 190
OCR_BAND_MAX_SCALE = 4.0

# A third OCR pass, over the horizontal gaps the band pass left empty.
#
# Measured on the corpus set: of 466 gold syllables never read, 345 sit in
# runs of one or two inside a line that was otherwise read, and 327 of the
# 466 are one or two letters long. The engine is not failing on the line, it
# is dropping the short words in it - `et`, `in`, `ad`, `a` - which is what a
# recognizer tuned for prose does when a token carries little context.
#
# A word the engine skipped leaves a hole: a stretch of the band that no
# returned box covers, with ink still in it. Cropping to that hole and
# reading it on its own gives the engine one short token filling the frame
# instead of a small one adrift in a long line.
#
# Two guards, because a narrow strip is exactly where an OCR engine invents
# things. The gap must be wide enough to hold a word at all, and it must
# actually contain ink - the same "make it prove there is something there"
# rule the dropped staff line uses in preprocess._fill_dropped_lines.
OCR_GAP_PASS = True
OCR_GAP_MIN_WIDTH_RATIO = 0.7    # of the band height, so ~1 narrow letter
OCR_GAP_PAD_RATIO = 0.15         # of the band height, added each side
OCR_GAP_MIN_INK = 0.02           # fraction of gap pixels that must be dark
OCR_GAP_TARGET_HEIGHT = 260      # gaps are small; magnify them further
OCR_GAP_MAX_SCALE = 8.0


def _resample_lanczos():
    from PIL import Image as _Image

    return getattr(getattr(_Image, "Resampling", _Image), "LANCZOS")


_RESAMPLE_LANCZOS = _resample_lanczos()


def _ocr_words(image, y_offset: float, lang: str,
               scale: float = 1.0) -> list["Word"]:
    """Every word one OCR pass returns, shifted into page coordinates.

    `scale` says how much the image was enlarged before recognition, so the
    boxes can be brought back to the page's own coordinates.
    """
    import winocr

    operation = winocr.recognize_pil(image, lang)
    result = operation.get() if hasattr(operation, "get") else operation

    words: list[Word] = []
    for line in result.lines:
        for word in line.words:
            rect = word.bounding_rect
            text = word.text.strip()
            if not text:
                continue
            if re.search(r"[A-Za-zÀ-ÿœæŒÆ]", text):
                text = text.translate(CONFUSIONS)
            words.append(
                Word(text=text, x=float(rect.x) / scale,
                     y=float(rect.y) / scale + y_offset,
                     w=float(rect.width) / scale,
                     h=float(rect.height) / scale)
            )
    return words


# How deep below a staff its lyric line can reach, in staff spacings.
#
# The band used to run to the next staff, which is right when the two are a
# line of lyrics apart and wrong when they are a chant apart. Between two
# chants the Antiphonale prints its headings - `Canticum`, `Benedictus`,
# `PSALMUS`, a page cross-reference - and those fell inside the band and
# were read as lyrics, interleaved by x with the real ones: page 1 came
# back with `AD lau des hym MAT nus UTI NAS` for a line reading
# `laudes hymnus`.
#
# Measured over pages 1, 3, 7, 15 and 22, by the depth of each OCR word
# below its staff: lyrics occupy 1.0 to 2.5 spacings (233 words), and the
# next thing down is at 3.0 and is a heading every time. 2.9 sits in that
# empty lane.
#
# 1.7 was tried first, on the reasoning that a lyric line starts 0.30 down
# and is 0.6 tall. That reasoning was wrong about where the line ENDS - 59
# real words sit at depth 2.0 - and it cost 3 points of PDF note accuracy,
# 39.3% to 36.2%. Where a measurement is cheap, do not reason from the
# typography.
#
# Note this only ever bites on a chant break. Two staves of one chant are
# about 3.4 spacings apart, so the old bound already fell near 3.2.
LYRIC_BAND_DEPTH = 2.9


def _lyric_bands(image_path: Path) -> list[tuple[int, int]]:
    """Top and bottom of the strip of text under each staff."""
    import cv2

    from pipeline import preprocess

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    binary = preprocess.sauvola_threshold(gray)
    staves, _ = preprocess.detect_staves(binary)
    height = gray.shape[0]
    bands: list[tuple[int, int]] = []
    for index, staff in enumerate(staves):
        spacing = float(staff.spacing)
        top = max(0, int(staff.line_y[3] + 0.30 * spacing))
        bottom = (
            int(staves[index + 1].line_y[0] - 0.20 * spacing)
            if index + 1 < len(staves)
            else int(staff.line_y[3] + 4.0 * spacing)
        )
        bottom = min(height, bottom,
                     int(staff.line_y[3] + LYRIC_BAND_DEPTH * spacing))
        if bottom - top > 4:
            bands.append((top, bottom))
    return bands


def _page_image(image_path: Path):
    """The page as PIL RGB, loaded so that the OCR can actually read it.

    These scans are 16-bit greyscale - PIL reports mode `I;16` - and PIL's
    own `convert("RGB")` on that mode does not rescale the 16-bit range
    into the 8-bit one. What reaches the OCR is a washed-out image, and it
    silently loses about a third of the words: chant 4308 came back with 33
    words instead of 51 and never saw its last line at all, 4470 with 21
    instead of 39. Loading through OpenCV, which does rescale, fixes both.
    Pages already stored 8-bit (mode `L`) read identically either way, so
    this costs nothing where it is not needed.
    """
    import cv2
    from PIL import Image

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:                      # unreadable by OpenCV; let PIL try
        return Image.open(image_path).convert("RGB")
    return Image.fromarray(gray).convert("RGB")


def _gap_words(crop, band_top: float, lang: str,
               found: Sequence["Word"], scale: float) -> list["Word"]:
    """Re-read the stretches of a lyric band that came back empty.

    `crop` is the band as it was handed to the OCR - already enlarged by
    `scale` - while `found` holds the words that pass returned, in PAGE
    coordinates. The two are not the same frame, so everything here is done
    in the crop's own pixels and converted back once at the end.

    See OCR_GAP_PASS above for why this pass exists.
    """
    import numpy as np

    height = crop.height
    if not height or not OCR_GAP_PASS:
        return []
    min_width = OCR_GAP_MIN_WIDTH_RATIO * height
    pad = OCR_GAP_PAD_RATIO * height

    # The x stretches no returned word covers.
    spans = sorted(((w.x * scale), (w.x + w.w) * scale) for w in found)
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for left, right in spans:
        if left - cursor >= min_width:
            gaps.append((cursor, left))
        cursor = max(cursor, right)
    if crop.width - cursor >= min_width:
        gaps.append((cursor, float(crop.width)))
    if not gaps:
        return []

    grey = np.asarray(crop.convert("L"))
    dark = grey < 128
    out: list[Word] = []
    for left, right in gaps:
        x0 = max(0, int(left - pad))
        x1 = min(crop.width, int(right + pad))
        if x1 - x0 < min_width:
            continue
        window = dark[:, x0:x1]
        if not window.size or window.mean() < OCR_GAP_MIN_INK:
            continue                      # blank paper, nothing was missed
        piece = crop.crop((x0, 0, x1, height))
        inner = 1.0
        if piece.height < OCR_GAP_TARGET_HEIGHT:
            inner = min(OCR_GAP_MAX_SCALE,
                        OCR_GAP_TARGET_HEIGHT / piece.height)
        if inner > 1.01:
            piece = piece.resize(
                (max(1, int(round(piece.width * inner))),
                 max(1, int(round(piece.height * inner)))),
                _RESAMPLE_LANCZOS,
            )
        else:
            inner = 1.0
        # _ocr_words already divides by `inner`, so its x is relative to
        # the piece in page units; the piece's own offset is x0 crop-pixels,
        # which is x0 / scale page-pixels.
        for word in _ocr_words(piece, band_top, lang, scale * inner):
            out.append(Word(text=word.text, x=word.x + x0 / scale, y=word.y,
                            w=word.w, h=word.h))
    return out


def read_words(image_path: Path) -> list[Word]:
    """OCR the page, returning positioned words."""

    lang = _ocr_engine_lang()
    if lang is None:
        raise RuntimeError(
            "no Windows OCR language available; install one via "
            "Settings > Time & Language, or run recognition without lyrics"
        )

    image = _page_image(image_path)
    page = _ocr_words(image, 0.0, lang)
    if not USE_BAND_OCR:
        return page

    # Enlarge a band before reading it. The engine has no Latin model and
    # is sized for screen text; a GregoBase render puts the lyric line at
    # about fifteen pixels tall, which is where its accuracy falls away.
    # Enlarging costs nothing but time and cannot lose information.
    banded: list[Word] = []
    for top, bottom in _lyric_bands(image_path):
        crop = image.crop((0, top, image.width, bottom))
        scale = 1.0
        if crop.height and crop.height < OCR_BAND_TARGET_HEIGHT:
            scale = min(OCR_BAND_MAX_SCALE,
                        OCR_BAND_TARGET_HEIGHT / crop.height)
        if scale > 1.01:
            crop = crop.resize(
                (max(1, int(round(crop.width * scale))),
                 max(1, int(round(crop.height * scale)))),
                _RESAMPLE_LANCZOS,
            )
        else:
            scale = 1.0
        here = _ocr_words(crop, float(top), lang, scale)
        # Same band, read again where the first reading left holes.
        here.extend(_gap_words(crop, float(top), lang, here, scale))
        banded.extend(here)
    if not banded:
        return page

    def overlaps(a: Word, b: Word) -> bool:
        return (a.x < b.x + b.w and b.x < a.x + a.w
                and a.y < b.y + b.h and b.y < a.y + a.h)

    merged = list(banded)
    merged.extend(w for w in page if not any(overlaps(w, b) for b in banded))
    merged.sort(key=lambda w: (w.y, w.x))
    return merged


def lyric_words_for_staff(
    words: Sequence[Word], staff, next_staff_top: float | None
) -> list[Word]:
    """The words belonging to one staff's lyric line.

    The lyric line sits below the staff's bottom line and above the next
    staff. Page furniture (mode annotations, psalm references) sits above or
    beside the staff and is excluded by the band.
    """
    spacing = float(staff.spacing)
    band_top = staff.line_y[3] + 0.4 * spacing
    band_bottom = (
        next_staff_top - 0.2 * spacing
        if next_staff_top is not None
        else staff.line_y[3] + 4.0 * spacing
    )
    found = sorted(
        (w for w in words if band_top <= w.y + w.h / 2 <= band_bottom),
        key=lambda w: w.x,
    )
    # Drop section markers wherever they fall. `Ant.` and `Ps.` head a
    # line, but `T.P.` introduces the Eastertide variant part-way through,
    # so position alone will not find them. None of these is a Latin word,
    # which is what makes removing them safe.
    # Removing the `T. P.` marker was tried twice and MEASURED HARMFUL
    # both ways - as a lone-consonant rule (-0.7) and as a targeted pair
    # (-0.2). The reason is not obvious and worth recording: the marker
    # sits over real music, so deleting its tokens does not delete their
    # notes; the notes simply fall onto the next syllable and corrupt one
    # that was right. Left in, the marker is a harmless placeholder.
    drop = set()
    for i in range(len(found) - 1):
        a = re.sub(r"[^a-z]", "", found[i].text.lower())
        b = re.sub(r"[^a-z]", "", found[i + 1].text.lower())
        if False:   # measured: costs 0.2, see below
            drop.add(i)
            drop.add(i + 1)

    kept = []
    for index, word in enumerate(found):
        if index in drop:
            continue
        plain = re.sub(r"[^a-z]", "", word.text.lower())
        if plain in _SECTION_MARKERS:
            continue
        kept.append(word)
    return kept


_PUNCT_ONLY = re.compile(r"^[\W_]+$")

# What a printed hyphen measures.
#
# Loosening these was tried and MEASURED HARMFUL. Raising the height limit
# from 4 pixels to 8 does find far more dash-shaped ink - 269 of the 294
# printed hyphens on the benchmark, against 193 - but only 7 more of them
# land in a word, and those land in the wrong places: syllable alignment
# fell from 71.7% to 70.3%. The extra glyphs are mostly not hyphens.
#
# Joining words across a dash in the GAP between them was tried too, and
# adds nothing: OCR attaches the dash to the preceding word (`génu-`), so
# it is almost never in the gap to begin with.
# How often a word must occur before the decorated capital is believed to
# be a separate word rather than that word's first letter. `O Rex gentium`
# opens with a lone O; `QUem` does not.
INITIAL_SPLIT_MIN_COUNT = 50

# How far left of its syllable a note may sit, as a fraction of staff
# spacing. Fitted by scripts/evaluate_alignment.py.
SYLLABLE_REACH_RATIO = 0.20

DASH_MIN_WIDTH = 0.15          # fraction of staff spacing
DASH_MAX_WIDTH = 0.50
DASH_MAX_HEIGHT = 4            # pixels
DASH_CLEARANCE = 2             # ink allowed directly above or below

# Divide unhyphenated words using the corpus's syllabification. See
# split_syllables; measured by scripts/evaluate_alignment.py.
USE_LEXICON_SYLLABLES = True

# Divide a word the vocabulary cannot identify by the neume columns
# standing over it. See split_by_columns.
USE_COLUMN_SYLLABLES = True

# Whether a word's inner boundaries are moved onto the gaps between its
# neumes when the two counts agree, and how far left of the word's own span
# a column may sit and still count as its - a neume is centred over the
# syllable, so its leftmost head starts before the text does.
USE_COLUMN_SNAP = True
COLUMN_SNAP_REACH = 0.3

# Guards on that division: how many letters a word must carry before it is
# worth dividing at all, and how many letters each proposed syllable must
# be able to claim. Fitted by scripts/evaluate_alignment.py.
COLUMN_SPLIT_MIN_LETTERS = 4
COLUMN_SPLIT_LETTERS_EACH = 2.5

# How often a word must occur in the corpus before a single-letter
# correction to it is trusted over what the OCR actually read.
OCR_FIX_MIN_COUNT = 5

# Setting syllable spans from the printed hyphens, rather than dividing the
# word's box in proportion to letter counts, has been measured twice and
# kept off both times - but for different reasons, which is worth writing
# down so it is not tried a third time blind.
#
# The first measurement, before the OCR was fixed, made it slightly HARMFUL
# (73.0% -> 72.8%). Re-measured afterwards it is no longer harmful, but it
# is not an improvement either: the benchmark rose 81.1% -> 81.3% while the
# 40 held-out corpus chants fell 72.5% -> 72.4%. Both moves are around one
# syllable in six hundred, which is noise, and a change that only looks
# good on the set everything else was fitted to has not been shown to work.
#
# There is a real reason it does not help as much as it should: the hyphen
# marks where the TEXT divides, and a neume is centred over its syllable, so
# the note boundary and the text boundary are not the same line. See
# split_syllables.
USE_DASH_SPANS = False

# Section markers printed between staves: "Ant.", "Ps.", "T.P.". They sit in
# the lyric band and OCR duly reads them, but they are not sung, so every
# one displaces a real syllable and takes its notes. Measured, they were the
# second commonest source of word error on the benchmark.
_SECTION_MARKERS = frozenset({"ant", "ps", "tp", "resp", "vs", "ant."})


def _match_case(original: str, replacement: str) -> str:
    """Give the corrected spelling the capitals the page actually shows.

    The lexicon stores each word's commonest form, which is usually lower
    case, so a correction would quietly turn the page's `QUem` into `quem`.
    The letters come from the corpus; the capitals come from the page.
    """
    out = []
    for index, char in enumerate(replacement):
        if index < len(original) and original[index].isupper():
            out.append(char.upper())
        else:
            out.append(char)
    return "".join(out)


def _pieces(word: Word) -> tuple:
    """The printed pieces of a word: its own, or the ones it already holds."""
    return word.fragments or ((word.text, word.x, word.w),)


def _letter_edges(word: Word, letters: int) -> list[float] | None:
    """x of every boundary between the letters of a rebuilt word.

    Letters are spread evenly inside each printed piece and not at all
    across the gaps between pieces, which is what the page does. Returns
    None unless the pieces account for exactly `letters` letters, so a word
    whose spelling the vocabulary changed falls back to the old division
    rather than being laid out against the wrong letter count.
    """
    pieces = word.fragments
    if len(pieces) < 2:
        return None
    counts = [sum(1 for c in text if c.isalpha()) for text, _x, _w in pieces]
    if sum(counts) != letters or any(c == 0 for c in counts):
        return None
    edges: list[float] = []
    for ((_text, x, w), count) in zip(pieces, counts):
        for k in range(count):
            edges.append(x + w * (k / count))
    last_text, last_x, last_w = pieces[-1]
    edges.append(last_x + last_w)
    return edges


def mend_words(words: list[Word]) -> list[Word]:
    """Rejoin words OCR split, and correct their spelling from the corpus.

    Square notation spaces text to fit the notes above it, so the gap
    between two words and the gap between two syllables of one word look
    the same. OCR therefore divides in the wrong place often - chant 18102
    reads every character correctly and still gets only a third of its
    words right, purely from where the spaces fell.

    The corpus settles it: `annunti` + `ate` is not two words, and `me` +
    `a` is `mea`. Boxes are merged along with the text, because the box is
    what decides which notes the word carries.

    Only joins the vocabulary makes unambiguous are taken; anything else is
    left as OCR read it.
    """
    if not lexicon.available() or not words:
        return words

    merged: list[Word] = []
    index = 0
    while index < len(words):
        word = words[index]

        # A word broken into THREE or more pieces has to absorb all of them,
        # so the hyphen join repeats on the word it has just built rather
        # than moving past it. Solesmes prints `Dó-mi-num` and OCR returns
        # `Dó-`, `mi-`, `num,`; joining only the first pair leaves `Dómi`
        # and `num` as two words, and both are then absent from the chant
        # being matched against. Measured before this: 80 of the 154 words
        # the gold never saw were halves of one word.
        while index + 1 < len(words):
            nxt = words[index + 1]
            same_line = abs(nxt.y - word.y) <= max(word.h, nxt.h) * 0.6
            if not (same_line and word.text.rstrip().endswith("-")):
                break
            word = Word(
                text=word.text.rstrip() + nxt.text,
                x=word.x, y=min(word.y, nxt.y),
                w=(nxt.x + nxt.w) - word.x,
                h=max(word.h, nxt.h),
                fragments=_pieces(word) + _pieces(nxt),
            )
            index += 1

        if index + 1 < len(words):
            nxt = words[index + 1]
            # Only join neighbours on the same lyric line and close enough
            # to be one word; a wide gap is a real space whatever the
            # vocabulary says.
            same_line = abs(nxt.y - word.y) <= max(word.h, nxt.h) * 0.6
            gap = nxt.x - (word.x + word.w)

            # A trailing hyphen is the page saying this syllable continues
            # into the next - Solesmes prints `vo-cá-tur` and OCR returns it
            # as three words, `vo-`, `cá-`, `tur`. That is direct evidence
            # from this page, so it outranks anything the vocabulary
            # suggests, and the hyphen is kept so the syllable division
            # survives into the GABC.
            # Syllables of ONE word are spaced to fit the notes above them,
            # so the gap inside a word can be far wider than the gap
            # between words - a melisma pushes them apart. A join the
            # vocabulary places on a syllable boundary is therefore allowed
            # a much wider gap than a speculative one.
            on_syllable = lexicon.splits_on_syllable(word.text, nxt.text)
            limit = (3.5 if on_syllable else 0.9) * max(word.h, nxt.h)
            if same_line and gap <= limit:
                joined = lexicon.resegment([word.text, nxt.text])
                if len(joined) == 1:
                    merged.append(Word(
                        text=joined[0],
                        x=word.x, y=min(word.y, nxt.y),
                        w=(nxt.x + nxt.w) - word.x,
                        h=max(word.h, nxt.h),
                        fragments=_pieces(word) + _pieces(nxt),
                    ))
                    index += 2
                    continue
        merged.append(word)
        index += 1

    # Correct each word's spelling once the joins are settled. A word the
    # page hyphenates keeps its division: the corrected letters are laid
    # back onto the parts that were printed, so only the spelling changes.
    corrected: list[Word] = []
    for word in merged:
        parts = [p for p in word.text.split("-") if p]
        if not parts:
            corrected.append(word)
            continue
        joined_text = "".join(parts)
        fix = lexicon.correct(joined_text)
        # Accents alone were the only correction allowed here, which left
        # every genuine misreading standing. The OCR has no Latin model and
        # confuses letters in ways the vocabulary can settle: `iecimus` is
        # not a word and `fecimus` is, one substitution away and 14 times in
        # the corpus; `iilius` is `Filius`, 443 times.
        #
        # A one-letter correction is taken only when all of this holds:
        # the word as read is NOT itself in the vocabulary, so a real word
        # is never "corrected" into another; the correction is the
        # lexicon's own confident match; it is the same length, so the
        # letters lay back onto the printed parts one for one and this
        # page's hyphenation survives; and the word it proposes is common
        # enough to be worth trusting over what was actually read.
        substitution = (
            fix.confident
            and fix.distance == 1
            and len(fix.word) == len(joined_text)
            and not lexicon.frequency(joined_text)
            and lexicon.frequency(fix.word) >= OCR_FIX_MIN_COUNT
        )
        if fix.changed and len(fix.word) == len(joined_text) and (
                not fix.distance or substitution):
            # Same letters, better accents: lay the corrected spelling back
            # onto the parts the page printed, so the hyphenation this page
            # gives us survives the correction untouched.
            spelled = _match_case(joined_text, fix.word)
            cursor = 0
            rebuilt: list[str] = []
            for part in parts:
                rebuilt.append(spelled[cursor:cursor + len(part)])
                cursor += len(part)
            corrected.append(Word(
                text="-".join(rebuilt),
                x=word.x, y=word.y, w=word.w, h=word.h,
                fragments=word.fragments,
            ))
        else:
            corrected.append(word)
    return corrected


def split_syllables(words: Sequence[Word], dashes=None) -> list[Syllable]:
    """Break hyphenated words into positioned syllables.

    Solesmes prints the hyphenation ("pa-cí-fi-cus"), so the split is given,
    not guessed. A syllable's x-span is its share of the word's box,
    proportional to its length in characters — crude, but the spans only
    need to be right relative to note columns a staff-space away.
    """
    syllables: list[Syllable] = []
    for word in words:
        text = word.text
        if _PUNCT_ONLY.match(text) and "*" not in text:
            continue

        parts = [p for p in text.split("-") if p != ""]
        if not parts:
            continue

        # Where the printed hyphen was lost, the corpus supplies the
        # division. This is governed by USE_LEXICON_SYLLABLES because it
        # trades one measure against another: it costs word accuracy, since
        # a stranded syllable reads as a broken word, but syllable division
        # is what a transcription is actually made of. Judged by
        # scripts/evaluate_alignment.py.
        if USE_LEXICON_SYLLABLES and lexicon.available():
            # Look up the WHOLE word, not the fragments. OCR loses some
            # internal hyphens but not others: `gé-nu-it` comes back as
            # `génu-` + `it`, and honouring only the surviving hyphen gives
            # two syllables where the page prints three. The lexicon knows
            # the complete word, so where it divides further than the
            # printed hyphens do, it is seeing a hyphen OCR dropped.
            #
            # It never divides LESS than the print: a hyphen that was read
            # is direct evidence from this page and always kept.
            fix = lexicon.correct("".join(parts))
            if not fix.distance and len(fix.syllables) > len(parts):
                parts = list(fix.syllables)
            else:
                # A word broken across a staff never reaches the vocabulary
                # whole. `benedíxit` is printed `be-ne-dí-` at the end of
                # one staff and `xit` at the start of the next, so what
                # arrives here is `benedi`, which is not a word and divides
                # into nothing. Ask about each printed part on its own
                # instead: `bene` IS a word, divided be-ne.
                #
                # Only a part the vocabulary knows exactly is divided, so a
                # fragment that is not a word - `benedi` itself, or OCR
                # rubbish like `iitraque` - is left as the page printed it.
                divided: list[str] = []
                for part in parts:
                    piece = lexicon.correct(part)
                    if not piece.distance and len(piece.syllables) > 1:
                        divided.extend(piece.syllables)
                    else:
                        divided.append(part)
                if len(divided) > len(parts):
                    parts = divided
        if lexicon.available():
            fix = lexicon.correct("".join(parts))
            if fix.changed and not fix.distance and len(fix.word) == len(
                    "".join(parts)):
                # Same letters, better accents: redistribute onto the parts
                # the page actually printed, so hyphenation is untouched.
                spelled = _match_case("".join(parts), fix.word)
                cursor = 0
                rebuilt = []
                for part in parts:
                    rebuilt.append(spelled[cursor:cursor + len(part)])
                    cursor += len(part)
                parts = rebuilt
        total = sum(sum(1 for c in p if c.isalpha()) for p in parts)

        # Where the printed hyphens fall inside this word, they ARE the
        # syllable boundaries. Dividing the box in proportion to letter
        # counts is a guess - letters differ in width, and the guess decides
        # which notes each syllable claims. Use the dashes when there are
        # exactly as many as the divisions need.
        edges: list[float] | None = None
        if USE_DASH_SPANS and dashes and len(parts) > 1:
            inside = sorted(
                dx for dx, dy in dashes
                if word.x < dx < word.x + word.w
                and word.y - 0.2 * word.h <= dy <= word.y + 1.2 * word.h
            )
            if len(inside) == len(parts) - 1:
                edges = [word.x] + inside + [word.x + word.w]

        # Failing printed dashes, honour the printed pieces. `ad-` and
        # `o-ré-` are two words on the page with a whole staff space
        # between them; joined into one box and divided by letter count,
        # `o` lands in that empty space and its notes go to `ré`.
        if edges is None:
            letter_edges = _letter_edges(word, total)
            if letter_edges is not None:
                cuts = [0]
                for part in parts:
                    cuts.append(cuts[-1] + sum(1 for c in part if c.isalpha()))
                if cuts[-1] == total:
                    edges = [letter_edges[c] for c in cuts]

        cursor = word.x
        for i, part in enumerate(parts):
            if edges is not None:
                cursor = edges[i]
                share = edges[i + 1] - edges[i]
            else:
                letters = sum(1 for c in part if c.isalpha())
                share = word.w * (letters / total) if total else word.w
            syllables.append(
                Syllable(
                    text=part,
                    x0=cursor,
                    x1=cursor + share,
                    y=word.y,
                    word_final=(i == len(parts) - 1),
                )
            )
            cursor += share
    return syllables


def snap_to_columns(syllables: Sequence[Syllable],
                    column_xs: Sequence[float],
                    spacing: float) -> list[Syllable]:
    """Put a word's inner boundaries midway between its neumes.

    split_syllables knows how many syllables a word has but not where they
    sit: it divides the box in proportion to letter counts, which is a
    guess, because square notation spaces text to fit the notes rather than
    the letters. Where a word carries exactly as many neume columns as it
    has syllables the correspondence is one-to-one and no guess is needed -
    the columns say where the divisions are.

    Measured over six AR pages, 73 of 140 multi-syllable words (52%) are
    that clean case. The rest carry a melisma somewhere, so which syllable
    owns which column is genuinely ambiguous and they are left alone. This
    is the same principle already used by split_by_columns for words the
    vocabulary could not divide at all; the difference is only that here
    the division is known and its placement is not.
    """
    if not USE_COLUMN_SNAP or not column_xs:
        return list(syllables)

    reach = COLUMN_SNAP_REACH * spacing
    out: list[Syllable] = []
    word: list[Syllable] = []
    for syllable in syllables:
        word.append(syllable)
        if not syllable.word_final:
            continue
        out.extend(_snap_word(word, column_xs, reach))
        word = []
    out.extend(_snap_word(word, column_xs, reach) if word else [])
    return out


def _snap_word(word: list[Syllable], column_xs: Sequence[float],
               reach: float) -> list[Syllable]:
    """One word's syllables, re-spanned onto its columns, or left as they are."""
    if len(word) < 2:
        return word
    low, high = word[0].x0, word[-1].x1
    inside = sorted(x for x in column_xs if low - reach <= x <= high)
    if len(inside) != len(word):
        return word                     # a melisma: which column owns what?
    edges = [word[0].x0]
    for index in range(1, len(inside)):
        edges.append((inside[index - 1] + inside[index]) / 2.0)
    edges.append(word[-1].x1)
    return [
        Syllable(text=s.text, x0=edges[i], x1=edges[i + 1], y=s.y,
                 word_final=s.word_final)
        for i, s in enumerate(word)
    ]


def split_by_columns(syllables: Sequence[Syllable],
                     column_xs: Sequence[float]) -> list[Syllable]:
    """Divide a syllable the vocabulary could not, using the neumes over it.

    Square notation spaces the text to fit the notes above it, so a word
    standing under several neume columns is usually several syllables even
    when neither the printed hyphens nor the corpus say so - the hyphen was
    lost to OCR and the word is not in the vocabulary. The columns are then
    the only evidence left about where it divides.

    Guarded twice, because splitting a word that really is one syllable
    costs more than leaving one undivided. The word must be long enough to
    be worth dividing at all (COLUMN_SPLIT_MIN_LETTERS), and every piece the
    division proposes must be able to claim at least
    COLUMN_SPLIT_LETTERS_EACH letters, so a four-column melisma over a short
    word does not shatter it into single letters.

    Boundaries fall midway between the columns, not at letter proportions:
    the columns are where the notes are, and the point of dividing here is
    to give each piece its own column.
    """
    if not USE_COLUMN_SYLLABLES or not column_xs:
        return list(syllables)

    out: list[Syllable] = []
    for syllable in syllables:
        text = syllable.text
        letters = sum(1 for c in text if c.isalpha())
        inside = sorted(
            x for x in column_xs if syllable.x0 <= x < syllable.x1
        )
        pieces = min(len(inside),
                     int(letters / COLUMN_SPLIT_LETTERS_EACH))
        if (pieces < 2 or letters < COLUMN_SPLIT_MIN_LETTERS
                or len(text) < pieces):
            out.append(syllable)
            continue

        # One column per piece, taking the leftmost `pieces` of them, and
        # the text divided evenly between them.
        edges = [syllable.x0]
        for index in range(1, pieces):
            edges.append((inside[index - 1] + inside[index]) / 2.0)
        edges.append(syllable.x1)

        step = len(text) / pieces
        cuts = [0] + [int(round(step * i)) for i in range(1, pieces)] + [len(text)]
        for index in range(pieces):
            part = text[cuts[index]:cuts[index + 1]]
            if not part:
                continue
            out.append(Syllable(
                text=part,
                x0=edges[index],
                x1=edges[index + 1],
                y=syllable.y,
                word_final=(syllable.word_final
                            and index == pieces - 1),
            ))
    return out


def align(
    reading, syllables: Sequence[Syllable], spacing: float | None = None
) -> list[tuple[Syllable | None, list]]:
    """Pair each syllable with its neume columns for one staff.

    Returns (syllable, [elements]) in reading order; a None syllable carries
    elements that precede the first syllable. Bars ride along with the
    column flow at their own x positions.
    """
    from pipeline import accidentals as acc_mod
    from pipeline import staffread as sr

    elements = reading.elements()
    if not syllables:
        return [(None, elements)] if elements else []

    # Column start x, per column index.
    column_x: dict[int, float] = {}
    for element in elements:
        if isinstance(element, sr.ReadNote):
            column_x.setdefault(element.column, element.x)

    ordered = sorted(syllables, key=lambda s: s.x0)
    boundaries = [s.x0 for s in ordered] + [float("inf")]

    # How far left of a syllable's span a note may sit and still belong to
    # it. A neume is centred over its syllable, so its leftmost head starts
    # before the text does. This was a bare 14 pixels, which is a scale bug:
    # it means one thing on a 34-pixel staff and another on a 60-pixel one.
    reach = SYLLABLE_REACH_RATIO * spacing if spacing else 14.0

    def owner(x: float) -> int:
        """Index of the syllable owning x.

        Containment wins first: a note over a syllable's own span belongs to
        it, however narrow the span (the `no` of a two-syllable word at a
        line start is only a few pixels wide, and a pure last-started rule
        hands its note to `bis`). Only notes past every span fall back to
        the last syllable started — the melisma rule.
        """
        for i, s in enumerate(ordered):
            if s.x0 - reach <= x <= s.x1:
                return i
        lo = -1
        for i, b in enumerate(boundaries[:-1]):
            if x >= b - reach:
                lo = i
            else:
                break
        return lo

    buckets: dict[int, list] = {i: [] for i in range(-1, len(ordered))}
    accidentals: list = []
    for element in elements:
        if isinstance(element, acc_mod.Accidental):
            accidentals.append(element)
            continue
        buckets[owner(element.x)].append(element)

    # An accidental belongs to the note it alters, and it is PRINTED BEFORE
    # that note - so by x it falls at the tail of the previous syllable's
    # span and would be assigned there. Gold spells it as part of the group
    # it governs: `gin(ixghwiHG)`, not `lon(ixfe) gin(ghwiHG)`.
    #
    # So each one is given to whichever syllable owns the first note at or
    # after it, and only falls back to its own x when no note follows -
    # which is a key signature at the end of a staff, if it happens at all.
    for accidental in accidentals:
        following = [n for n in elements
                     if isinstance(n, sr.ReadNote) and n.x >= accidental.x - 1e-6]
        if following:
            target = min(following, key=lambda n: n.x)
            buckets[owner(target.x)].append(accidental)
        else:
            buckets[owner(accidental.x)].append(accidental)

    # Notes that fall before the first syllable belong to it. A neume is
    # centred over its syllable, so its leading heads start left of the
    # text, and on a staff whose first word sits well right of the clef
    # they can start a long way left. Emitting them in a group of their own
    # puts them in the GABC with no text attached, where they are lost to
    # the reader and to every measurement: 635 notes on the corpus set,
    # 6.4% of everything written, sat in such groups.
    #
    # Bars are left behind, because a bar really does stand between
    # syllables rather than on one.
    if buckets[-1] and ordered:
        carried = [e for e in buckets[-1] if not isinstance(e, sr.ReadBar)]
        if carried:
            buckets[-1] = [e for e in buckets[-1] if isinstance(e, sr.ReadBar)]
            buckets[0] = carried + buckets[0]

    out: list[tuple[Syllable | None, list]] = []
    if buckets[-1]:
        out.append((None, buckets[-1]))
    for i, syllable in enumerate(ordered):
        out.append((syllable, buckets[i]))
    return out


# The differentia that closes an antiphon is always the same six letters:
# the vowels of `saeculorum amen`, printed `E u o u a e`.
DIFFERENTIA = ("e", "u", "o", "u", "a", "e")
DIFFERENTIA_MIN = 4


def _glyph_cut(notes: list[str]) -> int | None:
    """Where a slot's notes are already marked as two separate neumes.

    `_note_letters` keeps whatever follows a letter attached to it, so the
    reader's own glyph separators survive into the slot: `h/h` arrives as
    ["h/", "h"] and a podatus `gh` as ["g", "h"]. The first is two neumes
    and the second is one, and that is exactly the distinction the split
    below needs.
    """
    for index, note in enumerate(notes[:-1]):
        if note.rstrip().endswith(("/", "!")):
            return index + 1
    return None


def _name_the_differentia(tokens: list[str], _depth: int = 0) -> list[str]:
    """Put the euouae's letters on the notes that carry it.

    The differentia's notes are read; its text usually is not. It is six
    isolated vowels, which is what this OCR is worst at, and where it
    returns nothing the asterisk detector claims the ink instead - so a
    chant ends `E(j) u(j) o(i) u(j) (z) *(hf)` where the page reads
    `E u o u a e`. Measured on the corpus set, single-letter syllables are
    18.8% of gold and only 68.8% are produced; of those lost the letters
    are `u` 46, `e` 40, `a` 28, `o` 26 - the spelling of euouae and nothing
    else. 134 of 180 chants end in one, 129 of them exactly six syllables.

    Nothing is guessed about the music. The notes are already read; this
    supplies only the text the page prints under them, from a constant of
    the repertoire, in the way the vocabulary supplies a spelling.

    The region is found by walking back from the end over groups that are
    blank, marked with the choir's asterisk, or a single letter - a real
    word stops it, because the differentia has none. The groups are then
    cut or joined until there is one per letter, always cutting the
    leftmost group with a note to spare: the differentia opens `E u` on one
    pitch, drawn as a single group of two notes, and that is the group that
    needs splitting. Finally, every group that DID carry text has to agree
    with the letter its position calls for. If it does not, this is not a
    differentia and the chant is left as it was read.
    """
    region: list[tuple[int, str, str]] = []          # index, text, notes
    stopped_at: tuple[int, str, str] | None = None
    for index in range(len(tokens) - 1, -1, -1):
        token = tokens[index]
        match = re.fullmatch(r"(.*?)\((.*)\)", token)
        if match is None:
            break
        text, notes = match.group(1), match.group(2)
        if notes in ("z", "Z") or set(notes) <= set(":,;!") and notes:
            continue                                  # a bar or line break
        spoken = _spoken(text).lower()
        # A word of the chant stops the walk; the differentia has none. But
        # OCR joins the differentia's own vowels - `ou`, `ua` - into one
        # token, and on the AR pages it does so often. A short run made
        # only of euouae's letters is therefore still the differentia, and
        # its text is too unreliable to trust as a name, so it is carried
        # in as unnamed and re-labelled with the rest.
        if len(spoken) > 1:
            if not (len(spoken) <= 2 and set(spoken) <= set(DIFFERENTIA)):
                stopped_at = (index, text, notes)
                break
            spoken = ""
        region.append((index, spoken, notes))
    region.reverse()

    # The differentia's opening vowel is often glued to the last word of the
    # chant. OCR joins `ia.` and `E` into one token, or the asterisk
    # detector claims the ink where OCR returned nothing, and the vowel's
    # note ends up inside that word's final group - so the walk above stops
    # on a word that is holding part of what it was looking for. Chant 4634
    # reads `al(ef/gf)le(d)lú(d)ia.*(h/h)` and leaves only four groups for
    # six letters.
    #
    # The reader still marked the glyph boundary, so the notes after it can
    # be handed back as a group of their own and the walk redone. Only when
    # the region is genuinely short, only at a boundary the reader drew, and
    # only twice, so a word that simply ends in two neumes is not stripped.
    if (stopped_at is not None and _depth < 2
            and len(region) < len(DIFFERENTIA)):
        index, text, notes = stopped_at
        letters = _note_letters(notes)
        cut = _glyph_cut(letters)
        if cut is not None:
            head = list(letters[:cut])
            head[-1] = head[-1].rstrip()[:-1]
            rebuilt = list(tokens)
            rebuilt[index] = f"{text}({''.join(head)})"
            rebuilt.insert(index + 1, f"*({''.join(letters[cut:])})")
            return _name_the_differentia(rebuilt, _depth + 1)
    if not (DIFFERENTIA_MIN <= len(region) <= len(DIFFERENTIA) + 2):
        return tokens
    if not any(not text for _i, text, _n in region):
        return tokens                                 # nothing left to name

    slots: list[tuple[int, str, list[str]]] = [
        (index, text, _note_letters(notes)) for index, text, notes in region
    ]
    wanted = list(DIFFERENTIA)
    guard = 0
    while len(slots) < len(wanted) and guard <= len(DIFFERENTIA):
        guard += 1
        # Split where the READER already said one neume ends and the next
        # begins, before splitting anywhere else.
        #
        # Chant 9230 is the case. Its differentia arrives as five slots -
        # `E*(h/h) *(g) *(f) *(gh) e.(g)` - and needs six. The first slot is
        # two neumes and says so; the fourth is a podatus and says so. The
        # old rule skipped any slot carrying text, so it passed over the
        # `h/h` that had to be split and split the `gh` that had to be left
        # alone, which shifts every slot after it: gold `h h g f gh g` came
        # out `hh g f g h g`, four of six syllables wrong from one boundary.
        #
        # Text is no reason to refuse: the letter names the FIRST piece,
        # which is why the split keeps it there.
        for position, (index, text, notes) in enumerate(slots):
            cut = _glyph_cut(notes)
            if cut is None:
                continue
            head = list(notes[:cut])
            head[-1] = head[-1].rstrip()[:-1]   # drop the trailing separator
            slots[position:position + 1] = [
                (index, text, head), (index, "", notes[cut:])]
            break
        else:
            for position, (index, text, notes) in enumerate(slots):
                if len(notes) > 1 and not text:
                    slots[position:position + 1] = [
                        (index, "", notes[:1]), (index, "", notes[1:])]
                    break
            else:
                # Fewer groups than letters: some of the differentia was
                # never detected. Keep its END, which is the part that is
                # sure - a short differentia loses its opening vowels,
                # never its `a e`.
                wanted = wanted[len(wanted) - len(slots):]
                break
    # More groups than letters: the walk back reached past the start of the
    # differentia. Keep the LAST of them and leave the earlier ones exactly
    # as they were read - joining them instead would hand a letter two
    # notes where the books give it one, which 702 of 810 differentia
    # syllables in the corpus set do.
    if len(slots) > len(wanted):
        slots = slots[len(slots) - len(wanted):]
    if len(slots) != len(wanted):
        return tokens

    # Every slot that already carries text must be the letter its place
    # calls for, or this tail is something else.
    for (_index, text, _notes), letter in zip(slots, wanted):
        if text and text.lower() != letter:
            return tokens

    out = list(tokens)
    grouped: dict[int, list[str]] = {}
    for (index, _text, notes), letter in zip(slots, wanted):
        # A slot with no notes is not worth naming. `e()` renders as
        # nothing and tells the reader only that a syllable was expected -
        # and it is counted as a syllable we produced, which flatters one
        # measure while making the transcription no better.
        if not notes:
            continue
        grouped.setdefault(index, []).append(f"{letter}({''.join(notes)})")
    for index, pieces in grouped.items():
        out[index] = " ".join(pieces)
    return out


def _spoken(text: str) -> str:
    """A group's text with the marks that are not letters taken off."""
    return re.sub(r"[^0-9A-Za-zÀ-ſ]", "", text or "")


def _note_letters(notes: str) -> list[str]:
    """The individual notes of one group, as separate one-note groups."""
    return re.findall(r"[a-mA-M][^a-mA-M]*", notes)


def read_annotation(words: Sequence[Word], binary, staves) -> list[str]:
    """The annotation block ('Ant.', '8 g.') printed left of the first staff.

    In GABC this is the `annotation:` header, rendered above the initial —
    part of making the output look like the page. Words qualify when they sit
    left of where the staff's lines begin, above its top line. The psalm
    reference at top *right* never qualifies: it is reference apparatus, and
    it sits right of the staff.

    There are normally TWO lines: the office abbreviation and the mode. OCR
    reliably reads the first and just as reliably misses the second — '8 g.'
    is small, short and mostly digits. Re-reading the region on its own at
    several magnifications was tried and never recovered it.

    So the second line is found *geometrically* instead: its ink is counted
    even when its characters cannot be read, and an unread line is emitted as
    a `?` placeholder. Losing the line silently would leave the render
    quietly wrong; a placeholder is visible and one keystroke to fix.
    """
    from pipeline import staffread as sr

    if not staves:
        return []
    staff = staves[0]
    spacing = float(staff.spacing)
    staff_left, _ = sr.staff_extent(binary, staff)

    # The annotation column: left of the staff, down to the lyric line.
    region_right = staff_left - 0.1 * spacing
    region_bottom = staff.line_y[3] + 1.2 * spacing

    lines: dict[int, list[Word]] = {}
    for word in words:
        if word.x + word.w > region_right:
            continue
        if word.y + word.h > region_bottom:
            continue
        lines.setdefault(int(word.y // max(1.0, 0.8 * spacing)), []).append(word)

    read: list[tuple[float, str]] = []
    for _, line_words in sorted(lines.items()):
        text = " ".join(w.text for w in sorted(line_words, key=lambda w: w.x)).strip()
        if text:
            read.append((min(w.y for w in line_words), text))

    ink_rows = _annotation_ink_rows(binary, spacing, region_right, region_bottom)

    # Match each ink row to a line OCR managed to read; anything unmatched is
    # a line that is present on the page but unread.
    out: list[tuple[float, str]] = []
    for row_top in ink_rows:
        match = next(
            (t for (y, t) in read if abs(y - row_top) <= 0.9 * spacing), None
        )
        out.append((row_top, match if match else "?"))

    if not out:
        out = read

    return [text for _, text in sorted(out)][:2]


def _annotation_ink_rows(
    binary, spacing: float, region_right: float, region_bottom: float
) -> list[float]:
    """Row positions of text-sized ink in the annotation column.

    Only small components count: the decorated initial lives in the same
    column and would otherwise register as a line of its own.
    """
    import cv2
    import numpy as np

    right = int(max(1, region_right))
    bottom = int(max(1, region_bottom))
    if right < 8 or bottom < 8:
        return []

    region = (binary[0:bottom, 0:right] < 128).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(region, 8)

    tops: list[float] = []
    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]
        if h > 0.75 * spacing or w > 0.9 * spacing:
            continue    # the initial, or a fragment of it
        if area < 8:
            continue    # speckle
        tops.append(float(y))

    # Cluster component tops into text lines.
    rows: list[float] = []
    for top in sorted(tops):
        if rows and top - rows[-1] <= 0.7 * spacing:
            continue
        rows.append(top)
    return rows


def fix_accents(words: list[Word], binary, staves) -> None:
    """Repair í misread as f, using the accent mark itself as evidence.

    The acute accent is a small diagonal stroke above the letter. Where one
    is printed, the letter below cannot be an f — the engine merged the
    accent into the glyph. Only characters under a detected accent are
    touched, so genuine fs ('factórem') are safe.
    """
    import cv2
    import numpy as np

    if not staves:
        return
    spacing = float(staves[0].spacing)
    ink = (binary < 128).astype(np.uint8)
    n_labels, _, stats, centroids = cv2.connectedComponentsWithStats(ink, 8)

    # Accent candidates: small strokes, wider than tall or slightly diagonal.
    accents = []
    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]
        if not (0.12 * spacing <= w <= 0.45 * spacing):
            continue
        if not (2 <= h <= 0.3 * spacing):
            continue
        accents.append((x + w / 2.0, y + h))

    for word in words:
        if "f" not in word.text:
            continue
        # Accents sitting just above this word's box.
        overhead = [
            ax for ax, ab in accents
            if word.x - 4 <= ax <= word.x + word.w + 4
            and word.y - 0.6 * spacing <= ab <= word.y + 0.45 * word.h
        ]
        if not overhead:
            continue
        chars = list(word.text)
        per_char = word.w / max(1, len(chars))
        for i, ch in enumerate(chars):
            if ch != "f":
                continue
            centre = word.x + (i + 0.5) * per_char
            if any(abs(ax - centre) <= per_char * 1.2 for ax in overhead):
                chars[i] = "í"
        word.text = "".join(chars)


def find_dashes(binary, staves) -> list[tuple[float, float]]:
    """Centres of the printed hyphens on the page.

    A hyphen is a short horizontal stroke standing alone. The crossbars of
    t, e and f measure the same but carry their letter's ink directly above
    or below, so clear space in both directions is what identifies one.
    """
    import cv2
    import numpy as np

    if not staves:
        return []
    spacing = float(staves[0].spacing)
    ink = (binary < 128).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)

    found: list[tuple[float, float]] = []
    for label in range(1, count):
        x, y, w, h, _ = stats[label]
        if not (DASH_MIN_WIDTH * spacing <= w <= DASH_MAX_WIDTH * spacing):
            continue
        if h > DASH_MAX_HEIGHT:
            continue
        cx = int(x + w / 2)
        above = ink[max(0, y - int(0.35 * spacing)):y,
                    max(0, cx - 2):cx + 3].sum()
        below = ink[y + h:y + h + int(0.35 * spacing),
                    max(0, cx - 2):cx + 3].sum()
        if above > DASH_CLEARANCE or below > DASH_CLEARANCE:
            continue
        found.append((x + w / 2.0, y + h / 2.0))
    return found


def join_at_dashes(words: list[Word], dashes) -> list[Word]:
    """Join words the page hyphenates but OCR split apart.

    split_at_dashes looks for a dash INSIDE a word's box, which is the rarer
    case: when OCR drops a hyphen it usually breaks the word there too, so
    the dash ends up in the GAP between two OCR words and nothing inside
    either. Measured, that is why dash recovery contributed nothing at all -
    OCR reads 64% of the printed hyphens and the recovery pass was adding
    none of the rest.

    A dash sitting in the gap, at the height of the text, says those two
    fragments are syllables of one word. That is direct evidence from this
    page, and it settles divisions the corpus can only guess at - `omnes`
    is printed `o-mnes` in 636 corpus chants and `om-nes` in 521, so
    without the hyphen there is no right answer to pick.
    """
    if not words or not dashes:
        return words
    out: list[Word] = []
    index = 0
    while index < len(words):
        word = words[index]
        while index + 1 < len(words):
            nxt = words[index + 1]
            if abs(nxt.y - word.y) > max(word.h, nxt.h) * 0.6:
                break
            gap_left = word.x + word.w
            gap_right = nxt.x
            if gap_right - gap_left > 1.6 * max(word.h, nxt.h):
                break
            lo = min(word.y, nxt.y) + 0.15 * max(word.h, nxt.h)
            hi = max(word.y + word.h, nxt.y + nxt.h) - 0.15 * max(word.h, nxt.h)
            bridging = any(
                gap_left - 2 <= dx <= gap_right + 2 and lo <= dy <= hi
                for dx, dy in dashes
            )
            if not bridging:
                break
            joined = word.text.rstrip()
            if not joined.endswith("-"):
                joined += "-"
            word = Word(text=joined + nxt.text, x=word.x,
                        y=min(word.y, nxt.y),
                        w=(nxt.x + nxt.w) - word.x,
                        h=max(word.h, nxt.h),
                        fragments=_pieces(word) + _pieces(nxt))
            index += 1
        out.append(word)
        index += 1
    return out


def split_at_dashes(words: list[Word], binary, staves) -> None:
    """Restore hyphenation OCR dropped, from the printed dashes themselves.

    'Dó-mi-num' sometimes comes back as 'Dóminum' - the dashes are on the
    page but not in the text, and without them the syllable split cannot
    happen. The dashes are found geometrically inside each word's box and
    re-inserted at the proportional character position.
    """
    if not staves:
        return
    dashes = find_dashes(binary, staves)

    for word in words:
        if len(word.text) < 4:
            continue
        mid_y0 = word.y + 0.2 * word.h
        mid_y1 = word.y + 0.8 * word.h
        inside = sorted(
            dx for dx, dy in dashes
            if word.x < dx < word.x + word.w and mid_y0 <= dy <= mid_y1
        )
        if not inside:
            continue
        # A word can carry SOME of its hyphens and be missing others
        # ('vi-dístis?' has one of two), so existing hyphens don't exempt it
        # — they just mark positions already covered.
        chars = list(word.text)
        # Printed hyphens occupy real width in the word's box, exactly like
        # letters — mapping x to a character position must count them.
        per_char = word.w / max(1, len(chars))

        for dx in reversed(inside):
            index = int(round((dx - word.x) / per_char))
            index = max(1, min(len(chars) - 1, index))
            # Skip if a hyphen already sits at or beside this position —
            # that dash is one OCR already gave us.
            if "-" in chars[max(0, index - 2):index + 2]:
                continue
            chars.insert(index, "-")
        word.text = "".join(chars)


# Recovering a decorated initial from the vocabulary instead of the page.
#
# Template matching for these capitals reads 1 of 16 right on the AR PDF
# pages: there is no template for R at all, and the ones that exist miss at
# this scale. But the capital is the ONLY letter missing, and Latin is a
# closed vocabulary, so the word itself says which letter it was - `egem`
# can only be `regem`, `cce` only `ecce`.
#
# The test is a frequency ratio, not membership, because the corpus
# contains the same mutilated words we are trying to repair: `cce` really
# is in it 3 times, against `ecce` 933. Completing only when the whole word
# is an order of magnitude commoner than the fragment leaves genuine short
# words alone - `nil` occurs 58 times and no letter improves on it, `m`
# occurs 21 and `am` at 103 does not clear 10x.
INITIAL_COMPLETION_RATIO = 10
INITIAL_COMPLETION_MIN = 10

# The letters a decorated capital may be. J, K and W are left out: the
# Antiphonale uses classical spelling, and across AR I and II 13 lyric
# syllables begin with `j` against 1,179 with `i`. Without this, `oannes`
# completes to `Joannes` (118 in the corpus at large) rather than the
# `Ioannes` the books print (32).
INITIAL_LETTERS = "abcdefghilmnopqrstuvxyz"


def complete_initial(fragment: str) -> str:
    """The capital a decorated initial took with it, or "" if unsure."""
    if not fragment or not lexicon.available():
        return ""
    floor = max(lexicon.frequency(fragment) * INITIAL_COMPLETION_RATIO,
                INITIAL_COMPLETION_MIN)
    best, best_count = "", floor
    for letter in INITIAL_LETTERS:
        count = lexicon.frequency(letter + fragment)
        if count > best_count:
            best, best_count = letter, count
    return best.upper()


def read_initial(image_path: Path, binary, staves) -> str:
    """The decorated capital to the left of the first staff, as a letter.

    Chants open with a large ornamental capital standing before the staff;
    the lyric line continues without it, so OCR reads 'Uem' where the page
    says 'QUem'. The capital is found geometrically — the big component left
    of where the staff's lines begin — and read by OCR on its own crop,
    where its size stops confusing the layout analysis.
    """
    import cv2
    import numpy as np
    from PIL import Image
    import winocr

    from pipeline import staffread as sr

    if not staves:
        return ""
    staff = staves[0]
    spacing = float(staff.spacing)
    staff_left, _ = sr.staff_extent(binary, staff)

    ink = (binary < 128).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    best = None
    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]
        if area < 1.5 * spacing * spacing:
            continue
        if x + w > staff_left + 0.5 * spacing:   # must stand left of the staff
            continue
        if h < 1.5 * spacing:                    # a capital is tall
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return ""

    x, y, w, h, _ = best

    # Template matching first. These are display letters, not text: OCR
    # returns nothing for them at any magnification (measured across the
    # sample set), whereas the same letter is drawn identically on every
    # page, so correlation against labelled glyphs is both reliable and
    # cheap. Templates are built by scripts/build_initial_templates.py.
    letter = _match_initial_template(binary, (x, y, w, h))
    if letter:
        return letter

    # Fallback: OCR at text-like sizes, in case the glyph is a plain capital.
    pad = 12
    crop = binary[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    lang = _ocr_engine_lang()
    if lang is None:
        return ""
    for target_height in (48, 72, 32):
        scale = target_height / max(1, crop.shape[0])
        small = cv2.resize(
            crop,
            (max(1, int(round(crop.shape[1] * scale))), target_height),
            interpolation=cv2.INTER_AREA,
        )
        framed = cv2.copyMakeBorder(small, 24, 24, 24, 24,
                                    cv2.BORDER_CONSTANT, value=255)
        image = Image.fromarray(framed).convert("RGB")
        operation = winocr.recognize_pil(image, lang)
        result = operation.get() if hasattr(operation, "get") else operation
        text = "".join(line.text for line in result.lines).strip()
        letters = [ch for ch in text if ch.isalpha()]
        if letters:
            return letters[0].upper()
    return ""


_initial_cache: dict | None = None
_INITIAL_REF_HEIGHT = 96


def _initial_templates() -> dict:
    """{letter: image} for the decorated capitals, loaded once."""
    global _initial_cache
    if _initial_cache is not None:
        return _initial_cache

    import cv2

    _initial_cache = {}
    data_dir = Path(__file__).resolve().parent / "data"
    meta_path = data_dir / "initial_templates.json"
    if meta_path.exists():
        import json as _json

        meta = _json.loads(meta_path.read_text(encoding="utf-8"))
        for letter in meta:
            image = cv2.imread(str(data_dir / f"initial_{letter}.png"),
                               cv2.IMREAD_GRAYSCALE)
            if image is not None:
                _initial_cache[letter] = image
    return _initial_cache


def _match_initial_template(binary, box: tuple[int, int, int, int]) -> str:
    """Identify a decorated capital by correlation. '' when unsure."""
    import cv2
    import numpy as np

    templates = _initial_templates()
    if not templates:
        return ""

    x, y, w, h = box
    pad = 4
    crop = binary[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    if crop.size == 0:
        return ""

    ink = (crop < 128).astype(np.uint8) * 255
    # An explicit target size, floored at one pixel in each direction.
    # Scaling by a ratio raises when the result rounds to zero, which is
    # not hypothetical: an initial 600px tall on a PDF-rendered page gives
    # a scale small enough that a narrow glyph loses all its columns, and
    # pages 10 and 12 of AR I -25 crashed here before this.
    scale = _INITIAL_REF_HEIGHT / max(1, ink.shape[0])
    glyph = cv2.resize(
        ink,
        (max(1, int(round(ink.shape[1] * scale))), _INITIAL_REF_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )

    best_letter, best_score = "", -1.0
    for letter, template in templates.items():
        # Letters differ in width; compare on a common canvas rather than
        # requiring the search image to be larger than every template.
        width = max(glyph.shape[1], template.shape[1])
        canvas_a = np.zeros((_INITIAL_REF_HEIGHT, width), np.uint8)
        canvas_b = np.zeros((_INITIAL_REF_HEIGHT, width), np.uint8)
        canvas_a[:, :glyph.shape[1]] = glyph[:_INITIAL_REF_HEIGHT, :]
        canvas_b[:, :template.shape[1]] = template[:_INITIAL_REF_HEIGHT, :]
        response = cv2.matchTemplate(canvas_a, canvas_b, cv2.TM_CCOEFF_NORMED)
        score = float(response.max())
        if score > best_score:
            best_letter, best_score = letter, score

    # Below this the glyph is a letter we have no template for; returning
    # the nearest match would silently print the wrong capital.
    return best_letter if best_score >= 0.55 else ""


def find_asterisks(binary, staff, next_staff_top, words: Sequence[Word],
                   staff_left: float = 0.0) -> list[Word]:
    """The intonation asterisk, when OCR drops it.

    The '*' after the intonation matters — it marks where the choir joins —
    and Windows OCR misses it on some pages. It is found as a compact,
    dense, roughly square blob in the lyric band that no OCR word claims.
    """
    import cv2
    import numpy as np

    spacing = float(staff.spacing)
    band_top = int(staff.line_y[3] + 0.4 * spacing)
    band_bottom = int(
        next_staff_top - 0.2 * spacing
        if next_staff_top is not None
        else staff.line_y[3] + 4.0 * spacing
    )
    if band_bottom <= band_top:
        return []

    ink = (binary[band_top:band_bottom, :] < 128).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, 8)

    found: list[Word] = []
    for label in range(1, n_labels):
        x, y, w, h, area = stats[label]
        if not (0.28 * spacing <= w <= 0.85 * spacing):
            continue
        if not (0.28 * spacing <= h <= 0.85 * spacing):
            continue
        if not 0.6 <= w / h <= 1.6:
            continue
        if area < 0.35 * w * h:      # the star is dense at its centre
            continue
        cx = x + w / 2.0
        cy = y + band_top
        # The intonation asterisk lives inside the sung line, never out in
        # the margin — fragments of the decorated initial live there.
        if cx < staff_left + 2.0 * spacing:
            continue
        # Not inside any OCR word (with a little margin).
        if any(wd.x - 6 <= cx <= wd.x + wd.w + 6 and
               wd.y - 6 <= cy + h / 2 <= wd.y + wd.h + 6 for wd in words):
            continue
        found.append(Word(text="*", x=float(x), y=float(cy), w=float(w), h=float(h)))
    return found


def gabc_with_lyrics(
    readings, words: Sequence[Word], staves,
    binary=None, image_path: Path | None = None,
) -> str:
    """The full draft: clef, then syl(notes) with bars, per staff.

    Syllables of one word are glued without spaces (`pa(fd)cí(e)fi(fg)cus(g)`),
    words are separated by one space, and bars stand as their own groups —
    the shapes the GABC convention expects. Given `binary` and `image_path`,
    the decorated initial is restored onto the first syllable and dropped
    asterisks are recovered.
    """
    from pipeline import staffread as sr

    def notes_of(elements) -> str:
        """One syllable's notation: its neume columns, and any accidental.

        The accidental leads the group. Gold spells it `ga(ixhghiHGgo)` -
        the flat first, then the notes, even though the note it alters is
        the fourth of them - because the sign is printed before the whole
        neume, not before the one head it changes. Counted over the corpus,
        18,998 of the 20,530 groups holding an accidental put it first
        (92.5%); the rest are long melismas where a flat is introduced
        part-way through a syllable that spans a phrase.

        Columns belonging to ONE drawn glyph run together, and a new glyph
        is announced with sr.GLYPH_SEPARATOR. Without that mark the notation
        claims every note on the syllable is a single neume, and any descent
        followed by an ascent then reads as a porrectus whether the page
        draws one or not.
        """
        from pipeline import accidentals as acc_mod

        leading: list[str] = []
        out: list[str] = []
        column: list = []
        current = None
        last_glyph = None

        def close_column() -> None:
            nonlocal column, current, last_glyph
            if column:
                if (sr.EMIT_GLYPH_SEPARATORS and last_glyph is not None
                        and column[0].glyph != last_glyph):
                    out.append(sr.GLYPH_SEPARATOR)
                out.append(sr.gabc_tokens(column))
                last_glyph = column[-1].glyph
            column = []
            current = None

        for element in elements:
            if isinstance(element, sr.ReadNote):
                if current is not None and element.column == current:
                    column.append(element)
                else:
                    close_column()
                    column = [element]
                current = element.column
            elif isinstance(element, acc_mod.Accidental):
                leading.append(element.gabc)
        close_column()
        return "".join(leading) + "".join(out)

    def bars_of(elements) -> list[str]:
        return [f"({e.kind})" for e in elements if isinstance(e, sr.ReadBar)]

    tokens: list[str] = []          # complete space-separated output tokens
    pending = ""                    # word under construction
    word_start = 0                  # where the pending word begins in tokens

    def flush() -> None:
        nonlocal pending, word_start
        if pending:
            tokens.append(pending)
            pending = ""
        word_start = len(tokens)

    def place_bar(kind: str) -> None:
        """Emit a divisio without splitting the word being built.

        A bar separates words; it never falls inside one. When one arrives
        mid-word it is because the syllable spans - shares of a word's box,
        proportional to letter count - overlap a bar that really sits just
        before the word: measured, such bars land within half a space of
        the syllable's own start. Writing it where it arrived would break
        `sérvient` into `sérvi (,) ent`, so it goes in front of the word
        instead, which is where the page has it.
        """
        if pending:
            tokens.insert(word_start, kind)
        else:
            tokens.append(kind)

    header = ""
    dashes: list = []
    if binary is not None:
        words = [Word(**w.__dict__) for w in words]
        fix_accents(words, binary, staves)
        split_at_dashes(words, binary, staves)
        dashes = find_dashes(binary, staves)
        annotation = read_annotation(words, binary, staves)
        if annotation:
            header = "".join(f"annotation: {a};\n" for a in annotation) + "%%\n"

    clefs = [r.clef for r in readings if r.clef]
    tokens.append(f"({clefs[0]})" if clefs else "(c4)")

    initial = ""
    initial_used = False
    if binary is not None and image_path is not None:
        try:
            initial = read_initial(image_path, binary, staves)
        except Exception:
            initial = ""

    for idx, reading in enumerate(readings):
        staff = staves[reading.index]
        next_top = staves[idx + 1].line_y[0] if idx + 1 < len(staves) else None
        line_words = list(lyric_words_for_staff(words, staff, next_top))
        if binary is not None:
            from pipeline import staffread as _sr
            s_left, _ = _sr.staff_extent(binary, staff)
            line_words.extend(
                find_asterisks(binary, staff, next_top, line_words, s_left)
            )
            line_words.sort(key=lambda w: w.x)
        line_words = mend_words(line_words)
        if initial and line_words:
            first = line_words[0]
            joined = initial + first.text
            # Usually the capital opens the first word - `Q` + `Uem` is how
            # the page spells `QUem`. But sometimes it IS the first word:
            # `O Rex gentium` begins with a decorated O, and gluing it on
            # gives `Orex`. The vocabulary tells the two apart - keep them
            # separate when the word already stands on its own and the
            # join does not.
            glue = True
            if lexicon.available():
                # The word must be COMMON to stand on its own. `rex` occurs
                # 706 times and really is a word; `uem` occurs twice, is
                # junk from a mis-transcribed corpus chant, and taking it
                # for a word costs `QUem` its capital.
                if (lexicon.frequency(first.text) >= INITIAL_SPLIT_MIN_COUNT
                        and not lexicon._known(joined)):
                    glue = False
            if glue:
                line_words[0] = Word(text=joined, x=first.x, y=first.y,
                                     w=first.w, h=first.h)
            else:
                line_words.insert(0, Word(
                    text=initial, x=max(0.0, first.x - first.h),
                    y=first.y, w=first.h, h=first.h))
            initial = ""
            initial_used = True
        elif not initial_used and line_words:
            # No template matched. Every chant in these books opens on a
            # decorated capital, so the first word is missing one whether
            # or not the matcher could name it; ask the vocabulary.
            first = line_words[0]
            letter = complete_initial(first.text)
            if letter:
                line_words[0] = Word(text=letter + first.text, x=first.x,
                                     y=first.y, w=first.w, h=first.h)
            initial_used = True
        syllables = split_syllables(line_words, dashes)

        # The x of each distinct neume column on this staff, for the
        # column-based division of words the vocabulary cannot identify.
        column_xs: list[float] = []
        seen_columns: set[int] = set()
        for element in reading.elements():
            column = getattr(element, "column", None)
            if column is not None and column not in seen_columns:
                seen_columns.add(column)
                column_xs.append(element.x)
        syllables = split_by_columns(syllables, column_xs)
        syllables = snap_to_columns(syllables, column_xs,
                                    float(staff.spacing))

        for syllable, elements in align(reading, syllables,
                                        float(staff.spacing)):
            notes = notes_of(elements)
            if syllable is None:
                flush()
                if notes:
                    tokens.append(f"({notes})")
            else:
                text = syllable.text
                if initial and not initial_used:
                    # Fallback: the capital was not attached to a word
                    # above, so put it on the first syllable that appears.
                    text = initial + text
                    initial = ""
                pending += f"{text}({notes})"
                if syllable.word_final:
                    flush()
            for bar in bars_of(elements):
                place_bar(bar)

        flush()
        if idx < len(readings) - 1:
            tokens.append("(z)")

    flush()
    tokens = _name_the_differentia(tokens)
    if tokens and not tokens[-1].startswith("(::"):
        tokens.append("(::)")
    return header + " ".join(tokens)

"""Measure the pages rendered out of a PDF against GregoBase's own gold.

The sample sets are pre-cropped single-chant images. The pages that come out
of `photos/AR I -25.pdf` are nothing like them: whole photographed book
pages, several with two chants on them, several with no music at all. None
of the existing metrics say anything about those, so this one does.

The gold comes from GregoBase's page index, which lists which chants sit on
which printed page of Antiphonale Romanum I (source 53). The rendered file
`page_NNN.png` is printed page NNN + 2 - checked by incipit on every page,
starting with file 1, which GregoBase lists as carrying "Regem venturum
Dominum" and "Vox clara ecce intonat", and does.

Two things are scored, because two different things can be wrong:

  CHANTS   does the page split into the right number of chants? A page
           read as one chant when it holds two cannot be exported at all.
  NOTES    of the syllables we wrote for a chant, how many carry exactly
           the notes gold gives that syllable?

The note score counts OUR syllables, not gold's. A chant usually continues
onto the next page, so gold is longer than anything one page can hold, and
scoring against the whole of it would report a fraction of a page as a
failure. What this asks instead is: of what we did write, how much is right.

Usage:
    python scripts/evaluate_pdf.py
    python scripts/evaluate_pdf.py --pages 1 7 22
    python scripts/evaluate_pdf.py --show 20
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

from evaluate_alignment import _strip_markup, notes_only, units  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAGES_DIR = PROJECT_ROOT / "photos" / "AR I -25_pages"
DB_PATH = PROJECT_ROOT / "db" / "antiphonary.sqlite"

# GregoBase's source id for Antiphonale Romanum I, and the offset between the
# rendered file number and the page number printed on the page.
AR_SOURCE = 53
PAGE_OFFSET = 2


def fold(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", text)
                    if not unicodedata.combining(c))
    return "".join(c for c in plain if c.isalpha()).lower()


def gold_for_page(conn, printed: int) -> list[tuple[int, str, str]]:
    """(chant id, incipit, gabc) for every chant GregoBase puts on a page."""
    rows = conn.execute(
        "SELECT c.id, c.incipit, c.gabc FROM gregobase_page_index i "
        "JOIN gregobase_chants c ON c.id = i.chant_id "
        "WHERE i.source = ? AND i.page_number = ? ORDER BY i.sequence",
        (AR_SOURCE, printed)).fetchall()
    return [(r[0], r[1] or "", r[2] or "") for r in rows]


def word_units(source: str) -> list[tuple[str, str]]:
    """(word, all its notes) — the same reading with syllable splits merged.

    The Antiphonale and GregoBase genuinely disagree about where a word
    divides: the book prints `ad- o-ré- mus` and GregoBase writes
    `a-do-re-mus`. Our lexicon is built AR-first on purpose, so scoring
    syllable against syllable marks us wrong for being faithful to the page
    being read, and would push tuning toward the wrong convention.

    Merging the syllables of a word asks the question that survives the
    disagreement: does this word carry the right notes, in the right order?
    A word is a run of groups with no whitespace between them, which is how
    GABC writes one.
    """
    body = _strip_markup(source.split("%%", 1)[-1])
    words: list[tuple[str, str]] = []
    pending = ""
    notation = ""
    depth = 0
    fresh = True          # whitespace seen since the last group closed
    for ch in body:
        if ch == "(":
            depth += 1
            if depth == 1:
                notation = ""
                continue
        if ch == ")":
            depth -= 1
            if depth == 0:
                text = fold(pending)
                pending = ""
                if text:
                    if fresh or not words:
                        words.append((text, notation.strip()))
                    else:
                        last = words[-1]
                        words[-1] = (last[0] + text,
                                     last[1] + " " + notation.strip())
                    fresh = False
                continue
        if depth:
            notation += ch
        else:
            if ch.isspace():
                fresh = True
            pending += ch
    return words


def score_against(ours: Sequence[tuple[str, str]],
                  gold: Sequence[tuple[str, str]]) -> tuple[int, int]:
    """(our syllables matched in gold, of those how many carry right notes)."""
    matcher = SequenceMatcher(a=[g[0] for g in gold],
                              b=[o[0] for o in ours], autojunk=False)
    matched = right = 0
    for gi, oi, size in matcher.get_matching_blocks():
        for k in range(size):
            matched += 1
            if notes_only(gold[gi + k][1]) == notes_only(ours[oi + k][1]):
                right += 1
    return matched, right


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, nargs="*")
    parser.add_argument("--show", type=int, default=0)
    args = parser.parse_args(argv)

    if not DB_PATH.exists():
        print(f"no corpus database at {DB_PATH}")
        return 1
    conn = sqlite3.connect(DB_PATH)

    sys.path.insert(0, str(PROJECT_ROOT / "editor"))
    import server  # noqa: E402

    files = sorted(PAGES_DIR.glob("page_*.png"))
    if args.pages:
        wanted = {f"page_{n:03d}.png" for n in args.pages}
        files = [f for f in files if f.name in wanted]
    if not files:
        print(f"no rendered pages under {PAGES_DIR}")
        return 1

    pages_right = pages_total = continuations = 0
    our_syllables = matched_total = right_total = 0
    word_total = word_matched = word_right = 0

    print(f"{'file':>5} {'printed':>8} {'chants':>14} {'syllables':>10} "
          f"{'right notes':>12}  incipits")
    print("-" * 92)
    for path in files:
        number = int(path.stem.split("_")[1])
        printed = number + PAGE_OFFSET
        gold_chants = gold_for_page(conn, printed)

        try:
            result = server.run_detection(path)
        except Exception as exc:                              # noqa: BLE001
            print(f"{number:>5} {printed:>8}  reading failed: {exc}")
            continue
        ours = result.get("chants", [])

        # GregoBase indexes a chant under the page it STARTS on, so a page
        # whose first system finishes the previous page's chant carries one
        # block more than gold lists, and that block belongs to no gold
        # chant. Page 22 is such a page. Lining our blocks up from the
        # front would then score every chant against the wrong gold and
        # report the page as mis-split when it was read correctly.
        #
        # Which leading blocks are continuations is decided by evidence,
        # not assumed: try every offset and keep the one whose syllables
        # actually match gold best. A page read as one block too few has no
        # offset to choose and scores from the front, as before.
        expected = len(gold_chants)
        readings = [units(c["gabc"]) for c in ours]
        golds = [units(g[2]) for g in gold_chants]

        best_offset, best_score, best_rows = 0, -1, []
        for offset in range(max(1, len(ours) - expected + 1)):
            rows, total = [], 0
            for position, gold in enumerate(golds):
                index = offset + position
                if index >= len(readings):
                    break
                matched, right = score_against(readings[index], gold)
                rows.append((index, position, matched, right))
                total += right
            if total > best_score:
                best_offset, best_score, best_rows = offset, total, rows

        # The page is right when every gold chant got its own block and
        # nothing but identified continuations is left over.
        ok = (len(ours) - best_offset == expected) or (
            expected == 0 and len(ours) <= 1)
        pages_right += ok
        pages_total += 1
        continuations += best_offset

        scored = {index for index, _p, _m, _r in best_rows}
        for reading in readings:
            our_syllables += len(reading)
        for index, position, matched, right in best_rows:
            matched_total += matched
            right_total += right
            gold_words = word_units(gold_chants[position][2])
            our_words = word_units(ours[index]["gabc"])
            wm, wr = score_against(our_words, gold_words)
            word_total += len(our_words)
            word_matched += wm
            word_right += wr
        names = []
        for position in range(len(ours)):
            if position in scored:
                which = next(p for i, p, _m, _r in best_rows if i == position)
                names.append(gold_chants[which][1][:26])
            else:
                names.append("(continuation)")

        shown = (f"{len(ours)} of {expected}" if not best_offset
                 else f"{len(ours)}-{best_offset} of {expected}")
        print(f"{number:>5} {printed:>8} "
              f"{shown:>14} "
              f"{sum(len(units(c['gabc'])) for c in ours):>10} "
              f"{'':>12}  {'; '.join(names) if names else '-'}"
              + ("" if ok else "   <-- chant count differs"))

    print("\n" + "=" * 92)
    print(f"pages whose chant count matches GregoBase : "
          f"{pages_right}/{pages_total}")
    print(f"syllables written across all chants       : {our_syllables}")
    print(f"leading blocks read as continuations       : {continuations}")
    if matched_total:
        print(f"of those, found in the gold chant         : "
              f"{matched_total} ({100 * matched_total / max(1, our_syllables):.1f}%)")
        print(f"and carrying exactly the right notes      : "
              f"{right_total} ({100 * right_total / matched_total:.1f}% of "
              f"matched, {100 * right_total / max(1, our_syllables):.1f}% of "
              f"written)")
    if word_matched:
        print()
        print(f"WORDS (immune to the AR/GregoBase split disagreement)")
        print(f"words written across all chants           : {word_total}")
        print(f"of those, found in the gold chant         : "
              f"{word_matched} ({100 * word_matched / max(1, word_total):.1f}%)")
        print(f"and carrying exactly the right notes      : "
              f"{word_right} ({100 * word_right / word_matched:.1f}% of "
              f"matched, {100 * word_right / max(1, word_total):.1f}% of "
              f"written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

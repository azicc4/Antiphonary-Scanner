"""Build a chant-Latin lexicon: spelling, accents, and syllable division.

Measured on the benchmark, OCR reads 91.2% of characters correctly but
only 56.5% of whole words. That gap is the shape of the problem: the
errors are spread thinly, roughly one wrong letter per word, so almost
every word is nearly right and few are exactly right.

Chant Latin is a closed vocabulary, and the corpus holds 18,762 chants of
it with the text already divided into syllables and accented. So the
words the page can possibly contain are knowable in advance. This script
records them, with three things per word:

    spelling    the accented form - `Dómini`, not `Domini`. OCR loses
                accents and mistakes them for other letters, and the
                accent decides which syllable is stressed.
    syllables   how the word divides, taken from the GABC itself, which
                divides it exactly where the page does. This is what a
                transcription needs and what OCR cannot supply: it reads
                words, never syllables.
    frequency   how often the word occurs, to settle ties when a misread
                word is equally close to two real ones.

The key is the word with its accents stripped and lower-cased, so a
misreading that got the letters right and the accent wrong still finds
its entry.

Usage:
    python scripts/build_lexicon.py
    python scripts/build_lexicon.py --min-count 2
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "db" / "antiphonary.sqlite"
OUT_PATH = PROJECT_ROOT / "pipeline" / "data" / "lexicon.json"

MARKUP = re.compile(r"<[^>]*>|\[[^\]]*\]")


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    )


def key_of(word: str) -> str:
    """The lookup key: letters only, accents stripped, lower case."""
    return "".join(c for c in strip_accents(word) if c.isalpha()).lower()


def words_of(source: str) -> list[list[str]]:
    """Every word in one chant, as its list of syllables.

    Word boundaries are whitespace OUTSIDE the parentheses: in
    `QUem(h) vi(g)dístis?(hfhg)` the space before `vi` starts a word,
    while the join between `vi(g)` and `dístis?` does not.
    """
    body = MARKUP.sub(" ", source.split("%%", 1)[-1])
    words: list[list[str]] = []
    current: list[str] = []
    pending = ""
    depth = 0

    def flush_syllable() -> None:
        nonlocal pending
        text = "".join(c for c in pending if c.isalpha() or c in "'-")
        pending = ""
        if text:
            current.append(text)

    for ch in body:
        if ch == "(":
            depth += 1
            if depth == 1:
                flush_syllable()
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            continue
        if depth:
            continue
        if ch.isspace():
            flush_syllable()
            if current:
                words.append(list(current))
                current.clear()
            continue
        pending += ch

    flush_syllable()
    if current:
        words.append(list(current))
    return words


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # Two, not one. The shipped lexicon holds 19,552 words; building with
    # a floor of 1 gives 30,400, the extra 10,848 being words that appear
    # exactly once in 18,762 chants. Those are mostly corpus typos, and
    # every one of them is a candidate the spelling corrector can snap a
    # real word onto. Rebuilding with the default used to change the file's
    # size by half without saying so.
    parser.add_argument("--min-count", type=int, default=2,
                        help="drop words seen fewer times than this "
                             "(2 reproduces the shipped lexicon)")
    args = parser.parse_args(argv)

    if not DB_PATH.exists():
        print(f"no corpus database at {DB_PATH}")
        return 1

    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, gabc FROM gregobase_chants "
        "WHERE gabc IS NOT NULL AND gabc != ''"
    ).fetchall()
    # The chants of the books this pipeline actually reads. Taken from the
    # project's own book table rather than hard-coded, so adding a book
    # changes the lexicon with it.
    house = {
        row[0] for row in conn.execute(
            "SELECT chant_id FROM gregobase_chant_sources WHERE source IN "
            "(SELECT gregobase_source FROM book "
            " WHERE gregobase_source IS NOT NULL)"
        )
    }
    print(f"reading {len(rows)} chants, {len(house)} of them from the "
          f"Antiphonale Romanum")

    spellings: dict[str, Counter] = defaultdict(Counter)
    divisions: dict[str, Counter] = defaultdict(Counter)
    house_divisions: dict[str, Counter] = defaultdict(Counter)
    total_words = 0

    for chant_id, source in rows:
        try:
            for syllables in words_of(source):
                word = "".join(syllables)
                key = key_of(word)
                if not key or len(key) > 40:
                    continue
                total_words += 1
                spellings[key][word] += 1
                divisions[key]["|".join(syllables)] += 1
                if chant_id in house:
                    house_divisions[key]["|".join(syllables)] += 1

    # A malformed chant must not stop the build; the corpus is not curated.
        except Exception:                                  # noqa: BLE001, PERF203
            continue

    lexicon = {}
    for key, forms in spellings.items():
        count = sum(forms.values())
        if count < args.min_count:
            continue
        spelling, _ = forms.most_common(1)[0]
        # Where the Antiphonale itself divides this word, follow it - but
        # take only WHERE it splits, not how it spells. The two traditions
        # genuinely disagree about the split: AR closes the syllable on the
        # first consonant of a cluster and the corpus at large opens it -
        # om-nes against o-mnes (21 to 8 inside AR, 727 to 614 outside),
        # om-nis against o-mnis (15 to 0 inside), sanc-tus against san-ctus
        # (7 to 5 inside, 390 to 125 outside). The corpus-wide vote is near
        # even for these, so the majority that wins is close to arbitrary,
        # and it is the wrong one for the books being read.
        #
        # Spelling must NOT come from AR, which is why this matches on the
        # pattern of syllable lengths and then takes the commonest corpus
        # form having that pattern. AR chants open on a decorated initial,
        # so its own commonest strings are `EC-ce`, `DI-xit`, `DUM` - real
        # capitals on the page, wrong as the word's dictionary form. Of the
        # 368 words whose division AR would change, most differed only in
        # case; matching on lengths keeps just the genuine ones.
        house_forms = house_divisions.get(key)
        division = None
        if house_forms:
            wanted = tuple(
                len(key_of(part))
                for part in house_forms.most_common(1)[0][0].split("|")
            )
            for form, _count in divisions[key].most_common():
                if tuple(len(key_of(p)) for p in form.split("|")) == wanted:
                    division = form
                    break
        if division is None:
            division, _ = divisions[key].most_common(1)[0]
        lexicon[key] = {
            "w": spelling,
            "s": division.split("|"),
            "n": count,
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps({"words": lexicon}, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    size_kb = OUT_PATH.stat().st_size / 1024
    multi = sum(1 for v in lexicon.values() if len(v["s"]) > 1)
    accented = sum(1 for v in lexicon.values() if v["w"] != key_of(v["w"]))
    print(f"\n{total_words:,} word occurrences -> {len(lexicon):,} distinct words")
    print(f"   with a syllable division : {multi:,}")
    print(f"   carrying an accent       : {accented:,}")
    print(f"\nwrote {OUT_PATH.name} ({size_kb:.0f} KB)")

    common = sorted(lexicon.items(), key=lambda kv: -kv[1]["n"])[:8]
    print("\ncommonest words:")
    for key, entry in common:
        print(f"   {entry['w']:<16} {'-'.join(entry['s']):<20} {entry['n']:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

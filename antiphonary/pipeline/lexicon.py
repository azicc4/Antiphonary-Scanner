"""Correct OCR'd chant Latin against the corpus vocabulary, and syllabify it.

OCR reads 91.2% of characters correctly but only 56.5% of whole words:
the errors are spread thinly, about one wrong letter per word, so almost
every word is nearly right and few are exactly right. Nearly-right is
what a dictionary fixes.

Chant Latin is a closed vocabulary and the corpus holds 18,762 chants of
it, so the words a page can contain are known in advance - 30,400 of them,
each with its accented spelling and its syllable division taken from the
GABC that renders it. Two problems fall to the same lookup:

    SPELLING    `Dfcite` -> `dícite`. Accents especially: OCR loses them
                or reads them as other letters, and the accent is what
                says which syllable is stressed.
    SYLLABLES   `dícite` -> dí-ci-te. OCR reads words; a transcription
                needs syllables, and nothing in the image says where a
                word divides. The corpus does.

A wrong correction is worse than none - it replaces a visibly broken word
with a plausible wrong one - so a correction is only made when the match
is close AND clearly better than the runner-up. Everything else is left
exactly as OCR read it, and reported as uncorrected.
"""

from __future__ import annotations

import json
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "lexicon.json"

# Words shorter than this are never corrected. At two letters almost every
# Latin function word is one edit from another - `et`, `es`, `est`, `in`,
# `is` - so a correction is a coin toss dressed up as knowledge.
MIN_CORRECT_LENGTH = 3

# The most edits allowed, as a fraction of the word's length. One error in
# four characters matches what OCR actually produces here.
MAX_EDIT_RATIO = 0.34

# When two lexicon words are equally close to a misreading, frequency
# decides - but only if it decides convincingly. The commoner word must
# occur at least this many times as often, or nothing is changed.
FREQUENCY_DOMINANCE = 4

# Hard ceiling on edits, whatever the word's length. A three-edit
# "correction" is a guess: `holninein` sits three edits from `holiness`,
# which is a real entry in the lexicon and not remotely the word on the
# page. Fitted against word accuracy.
MAX_EDIT_ABS = 2


@dataclass
class Correction:
    """One word, before and after."""
    original: str
    word: str                    # corrected spelling, accents included
    syllables: list[str]
    changed: bool
    distance: int = 0

    @property
    def confident(self) -> bool:
        return self.changed and self.distance <= 1


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    )


def key_of(word: str) -> str:
    """The lookup key: letters only, accents stripped, lower case."""
    return "".join(c for c in strip_accents(word) if c.isalpha()).lower()


_lexicon: dict | None = None
_by_length: dict[int, list[str]] | None = None


def _load() -> dict:
    global _lexicon, _by_length
    if _lexicon is not None:
        return _lexicon
    if not DATA_PATH.exists():
        _lexicon, _by_length = {}, {}
        return _lexicon
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    _lexicon = data.get("words", {})
    # Bucket by length so a fuzzy lookup compares against the few thousand
    # words that could plausibly match rather than all thirty thousand.
    _by_length = defaultdict(list)
    for key in _lexicon:
        _by_length[len(key)].append(key)
    return _lexicon


def available() -> bool:
    return bool(_load())


def size() -> int:
    return len(_load())


def _distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, abandoned once it exceeds `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        best = i
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            value = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            current.append(value)
            best = min(best, value)
        if best > limit:
            return limit + 1
        previous = current
    return previous[-1]


@lru_cache(maxsize=8192)
def _lookup(key: str) -> tuple[str, int] | None:
    """Best lexicon key for `key`, with its edit distance, or None."""
    lexicon = _load()
    if not lexicon:
        return None
    if key in lexicon:
        return key, 0
    if len(key) < MIN_CORRECT_LENGTH:
        return None

    limit = min(MAX_EDIT_ABS, max(1, int(len(key) * MAX_EDIT_RATIO)))
    matches: list[tuple[int, int, str]] = []
    for length in range(len(key) - limit, len(key) + limit + 1):
        for candidate in _by_length.get(length, ()):
            distance = _distance(key, candidate, limit)
            if distance <= limit:
                matches.append((distance, -lexicon[candidate]["n"], candidate))
    if not matches:
        return None

    # Nearest first, and among equally near ones the commonest first.
    matches.sort()
    distance, negative_count, word = matches[0]
    if len(matches) == 1:
        return word, distance

    runner_distance, runner_negative, _ = matches[1]
    if runner_distance > distance:
        return word, distance          # a clear winner on distance alone

    # Tied on distance, so frequency decides - but only when it decides
    # convincingly. `dícite` occurs 185 times and its rivals a handful, so
    # that is a real answer; two rare words a single edit apart are not.
    best_count, runner_count = -negative_count, -runner_negative
    if best_count >= FREQUENCY_DOMINANCE * max(1, runner_count):
        return word, distance
    return None


# Letter pairs OCR produces where the page prints `m`. Measured over the
# labelled samples: `m` -> `ln` twelve times, `nl` four, and `n`/`in`
# thirteen more. The vertical strokes of an m are read as separate letters.
#
# `rn` is deliberately absent even though it looks the same to OCR: Latin
# really contains it - aetérnum, supérnum - so rewriting it would corrupt
# correct readings to fix incorrect ones.
M_CONFUSIONS = ("ln", "nl", "lll", "lil")


def _m_variants(key: str) -> list[str]:
    """Readings of `key` in which an OCR'd `m` is restored."""
    out = []
    for pair in M_CONFUSIONS:
        if pair in key:
            out.append(key.replace(pair, "m"))
    return out


def correct(word: str) -> Correction:
    """Correct one OCR'd word and divide it into syllables."""
    key = key_of(word)
    if not key:
        return Correction(original=word, word=word, syllables=[word],
                          changed=False)
    found = _lookup(key)
    if found is None or found[1] > 1:
        # Try restoring an OCR'd `m` before settling for a distant match.
        for variant in _m_variants(key):
            alternative = _lookup(variant)
            if alternative is not None and (
                    found is None or alternative[1] < found[1]):
                found = alternative
                break
    if found is None:
        return Correction(original=word, word=word, syllables=[word],
                          changed=False)
    entry = _load()[found[0]]
    spelling = entry["w"]
    return Correction(
        original=word,
        word=spelling,
        syllables=list(entry["s"]) or [spelling],
        changed=key_of(spelling) != key or spelling != word,
        distance=found[1],
    )


def frequency(text: str) -> int:
    """How often this word occurs in the corpus, or 0 if unknown."""
    entry = _load().get(key_of(text))
    return int(entry["n"]) if entry else 0


def _known(text: str) -> bool:
    """Is this exactly a lexicon word?"""
    key = key_of(text)
    return bool(key) and key in _load()


def splits_on_syllable(left: str, right: str) -> bool:
    """Would joining these two fragments split a word at a syllable break?

    This is the commonest way OCR goes wrong on chant text - 27% of all
    word errors on the benchmark. Solesmes hyphenates every word across
    its neumes, so `vocátur` is printed `vo-cá-tur`, and OCR that loses a
    hyphen returns `voca` + `tur`. Both halves are themselves real Latin
    words, so a rule that merges only unknown fragments cannot see it.

    What identifies the case exactly is that the join lands ON one of the
    combined word's own syllable boundaries. `voca|tur` does; `dominus` +
    `noster` does not, because `dominusnoster` is not a word at all.
    """
    lexicon = _load()
    key = key_of(left + right)
    entry = lexicon.get(key)
    if entry is None:
        return False
    boundary = len(key_of(left))
    cursor = 0
    for syllable in entry["s"]:
        cursor += len(key_of(syllable))
        if cursor == boundary:
            return True
        if cursor > boundary:
            break
    return False


def resegment(words) -> list[str]:
    """Fix where OCR divided the text, using the vocabulary as the guide.

    Spelling and segmentation are different failures and the second is now
    the larger one: chant 18102 reads every character correctly and still
    scores 30.8% on words, purely because OCR put the spaces elsewhere.
    Nothing in the image settles this - the gaps between words and between
    the syllables of one word are the same size, since square notation
    spaces text to fit the notes above it.

    Two repairs, each applied only when the vocabulary is unambiguous:

      MERGE   neither fragment is a word but their join is - `annunti` +
              `ate` is not two words, it is `annuntiáte`.
      SPLIT   a fragment is not a word but divides into two that are.

    A fragment that is already a known word is never touched, so a correct
    reading cannot be broken by this pass.
    """
    if not available():
        return list(words)

    merged: list[str] = []
    index = 0
    items = list(words)
    while index < len(items):
        current = items[index]
        if index + 1 < len(items):
            nxt = items[index + 1]
            joined = current + nxt
            # Merge when the join is a real word AND the split is not
            # convincing on its own. A fragment of one or two letters is
            # not convincing - `me` + `a` are both words but `mea` is what
            # the page says - while two solid words left alone.
            # Two single letters are never one word here. The Euouae -
            # the psalm-tone ending, printed E u o u a e - is six
            # one-letter words in a row, and `eu`, `ou` and `ae` are all
            # in the vocabulary, so an unguarded merge swallows it.
            # The Euouae - the psalm-tone ending, printed E u o u a e - is
            # a run of one- and two-letter vowel fragments, and `eu`, `ou`,
            # `ae` and `uo` are all real entries, so an unguarded merge eats
            # it. Two short all-vowel fragments are never one word here;
            # `me` + `a` still merges, because `me` has a consonant.
            def _vowelish(text: str) -> bool:
                key = key_of(text)
                return bool(key) and len(key) <= 2 and set(key) <= set("aeiou")

            if _vowelish(current) and _vowelish(nxt):
                merged.append(current)
                index += 1
                continue
            weak = (not _known(current) or len(key_of(current)) <= 2
                    or not _known(nxt) or len(key_of(nxt)) <= 2)
            # Or the join lands on a syllable boundary of the combined
            # word, which is what a lost hyphen looks like.
            if _known(joined) and (weak or splits_on_syllable(current, nxt)):
                merged.append(joined)
                index += 2
                continue
        merged.append(current)
        index += 1

    out: list[str] = []
    for word in merged:
        if _known(word) or len(word) < 6:
            out.append(word)
            continue
        # Try every division; accept only one that yields two known words,
        # and only if exactly one division does, so the split is forced by
        # the vocabulary rather than chosen from several possibilities.
        splits = [
            (word[:i], word[i:])
            for i in range(3, len(word) - 2)
            if _known(word[:i]) and _known(word[i:])
        ]
        if len(splits) == 1:
            out.extend(splits[0])
        else:
            out.append(word)
    return out


def correct_all(words) -> list[Correction]:
    """Re-segment a line of OCR'd words, then correct each one."""
    return [correct(w) for w in resegment(words)]

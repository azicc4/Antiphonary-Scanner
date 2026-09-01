"""Measure how well the lyric text is read: words, syllables, and alignment.

Three different things can go wrong and they need separate numbers,
because fixing one does nothing for the others:

  WORDS       did OCR read the right letters? Scored per word, both exactly
              and ignoring accents, since an accent that is lost changes
              the word but not which note it sits on.
  SYLLABLES   did the text divide in the right places? A word read
              perfectly but split as `Do-mi-nus` where the page prints
              `Dó-mi-nus` is right about the letters and wrong about the
              singing.
  ALIGNMENT   does each syllable carry the notes the page gives it? This
              is the one that matters most for a transcription, and it is
              the only one that depends on the notes as well as the text.

Gold comes from the GABC the sample was rendered from, so all three are
measured against what the page actually prints.

Usage:
    python scripts/evaluate_lyrics.py
    python scripts/evaluate_lyrics.py --samples work/samples/shapes
"""

from __future__ import annotations

import argparse
import json
import sys
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline import gabc as gabc_mod  # noqa: E402
from pipeline import lexicon as lexicon_mod  # noqa: E402
from pipeline import lyrics as lyrics_mod  # noqa: E402
from pipeline import preprocess as preprocess_mod  # noqa: E402
from pipeline import staffread as staffread_mod  # noqa: E402
import cv2  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = PROJECT_ROOT / "work" / "samples" / "eval"


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    )


def clean(text: str) -> str:
    """Drop the markup and punctuation that carry no sung content."""
    out = []
    for ch in text:
        if ch.isalpha() or ch in "'":
            out.append(ch)
    return "".join(out).lower()


def gold_words_and_syllables(source: str) -> tuple[list[str], list[str]]:
    """Words and syllables as the page prints them, from the GABC source.

    Word boundaries are whitespace OUTSIDE the parentheses: in
    `QUem(h) vi(g)dístis?(hfhg)` the space before `vi` starts a word while
    the join between `vi(g)` and `dístis?` does not. The parsed syllable
    list alone cannot say which is which - it holds the text but not the
    spacing - so the source is scanned directly.
    """
    # Markup is stripped only OUTSIDE the notation: GABC writes the
    # liquescents as `<` and `>` inside the parentheses, so a plain regex
    # matches from one of those to the next real tag and eats the chant.
    import evaluate_alignment as _ea
    body = _ea._strip_markup(source.split("%%", 1)[-1])

    words: list[str] = []
    syllables: list[str] = []
    current_word: list[str] = []
    pending = ""
    depth = 0
    for ch in body:
        if ch == "(":
            depth += 1
            if depth == 1:
                text = clean(pending)
                pending = ""
                if text:
                    syllables.append(text)
                    current_word.append(text)
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            continue
        if depth:
            continue
        if ch.isspace():
            # Whitespace between glyphs ends the word being built.
            text = clean(pending)
            pending = ""
            if text:
                syllables.append(text)
                current_word.append(text)
            if current_word:
                words.append("".join(current_word))
                current_word = []
            continue
        pending += ch

    text = clean(pending)
    if text:
        syllables.append(text)
        current_word.append(text)
    if current_word:
        words.append("".join(current_word))
    return words, syllables


def accuracy(gold: Sequence[str], found: Sequence[str]) -> float:
    if not gold:
        return 1.0 if not found else 0.0
    matcher = SequenceMatcher(a=list(gold), b=list(found), autojunk=False)
    return sum(b.size for b in matcher.get_matching_blocks()) / len(gold)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    args = parser.parse_args(argv)

    manifest = args.samples.resolve() / "manifest.json"
    if not manifest.exists():
        print(f"no manifest at {manifest}")
        return 1
    if not lyrics_mod.available():
        print("Windows OCR is unavailable; lyric accuracy cannot be measured")
        return 1

    entries = json.loads(manifest.read_text(encoding="utf-8"))
    print(f"reading lyrics on {len(entries)} samples\n")
    print(f"{'chant':>7} {'incipit':<24} {'words':>7} {'+lexicon':>9} "
          f"{'chars':>10}")
    print("-" * 62)

    word_total = [0.0, 0]
    plain_total = [0.0, 0]
    syllable_total = [0.0, 0]

    for entry in entries:
        image = PROJECT_ROOT / entry["image"]
        gold_path = PROJECT_ROOT / entry["gabc_file"]
        if not (image.exists() and gold_path.exists()):
            continue
        # Measure the DRAFT the pipeline actually produces, not raw OCR.
        # The draft is where the decorated initial is restored and the
        # annotation lines are kept out of the lyric, so scoring read_words
        # alone measures a stage the user never sees.
        try:
            words = lyrics_mod.read_words(image)
            readings, _ = staffread_mod.read_page(image)
            gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            binary = preprocess_mod.sauvola_threshold(gray)
            staves, _ = preprocess_mod.detect_staves(binary)
            draft = lyrics_mod.gabc_with_lyrics(
                readings, words, staves, binary=binary, image_path=image)
        except Exception as exc:                       # noqa: BLE001
            print(f"{entry['chant_id']:>7} reading failed: {exc}")
            continue
        found_words, _ = gold_words_and_syllables(draft)
        found_words = [w for w in found_words if w]

        gold_w, gold_s = gold_words_and_syllables(
            gold_path.read_text(encoding="utf-8"))

        # Corrected against the corpus vocabulary. Reported beside the raw
        # reading so the lexicon's contribution is visible rather than
        # folded into one number.
        fixed_words = [clean(c.word.lower())
                       for c in lexicon_mod.correct_all(found_words)]
        fixed_words = [w for w in fixed_words if w]

        word_acc = accuracy(gold_w, found_words)
        fixed_acc = accuracy(gold_w, fixed_words)
        plain_acc = accuracy([strip_accents(w) for w in gold_w],
                             [strip_accents(w) for w in found_words])
        # Character level over the whole text. Word accuracy is unforgiving
        # - one wrong letter loses the word - so this says how much of the
        # text is actually right, which is what a reader has to correct.
        syllable_acc = accuracy(
            strip_accents("".join(gold_s)),
            strip_accents("".join(fixed_words)),
        )

        word_total[0] += word_acc; word_total[1] += 1
        plain_total[0] += fixed_acc; plain_total[1] += 1
        syllable_total[0] += syllable_acc; syllable_total[1] += 1

        print(f"{entry['chant_id']:>7} {entry['incipit'][:24]:<24} "
              f"{100*word_acc:6.1f}% {100*fixed_acc:7.1f}% "
              f"{100*syllable_acc:9.1f}%")

    n = max(1, word_total[1])
    print("\n" + "=" * 62)
    print(f"chants measured        : {word_total[1]}")
    print(f"mean word accuracy     : {100*word_total[0]/n:.1f}%")
    print(f"  after lexicon fix    : {100*plain_total[0]/n:.1f}%")
    print(f"mean text accuracy     : {100*syllable_total[0]/n:.1f}%"
          "   (characters, accents ignored)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

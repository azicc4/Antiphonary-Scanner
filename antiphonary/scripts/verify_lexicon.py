"""Verify the chant-Latin lexicon and the corrections it makes.

The lexicon is the one component that can turn a visibly wrong reading
into an invisibly wrong one: replacing `dfcite` with a real Latin word
that is not the word on the page looks correct and is not. So the checks
are mostly about restraint - that it corrects when the evidence is clear
and declines when it is not.

Usage:
    python scripts/verify_lexicon.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import lexicon  # noqa: E402


def main() -> int:
    failures: list[str] = []

    def check(label, ok, detail=""):
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    print("the lexicon")
    check("data file present", lexicon.DATA_PATH.exists(),
          lexicon.DATA_PATH.name)
    if not lexicon.DATA_PATH.exists():
        print("\nrun scripts/build_lexicon.py first")
        return 1
    check("loads with a substantial vocabulary", lexicon.size() > 5000,
          f"{lexicon.size():,} words")

    # Words every chant book contains, with the accent that decides stress.
    print("\ncommon words are known, accents included")
    for plain, expected in (("dominum", "Dóminum"), ("dicite", "dícite"),
                            ("alleluia", "allelúia"), ("aeternum", "aetérnum")):
        result = lexicon.correct(plain)
        check(f"{plain} -> {expected}", result.word == expected, result.word)

    print("\nsyllable divisions come from the corpus")
    for word, expected in (("dominum", ["Dó", "mi", "num"]),
                           ("dicite", ["dí", "ci", "te"])):
        result = lexicon.correct(word)
        check(f"{word} divides as {'-'.join(expected)}",
              result.syllables == expected, "-".join(result.syllables))

    print("\nit corrects what OCR actually gets wrong")
    # `f` for `í` is the commonest confusion the English OCR pack makes.
    for wrong, expected in (("vidfstis", "vidístis"),
                            ("benedfcite", "benedícite"),
                            ("dfcite", "dícite")):
        result = lexicon.correct(wrong)
        check(f"{wrong} -> {expected}", result.word == expected,
              f"{result.word} (distance {result.distance})")

    print("\nand declines when the evidence does not choose")
    invented = lexicon.correct("xyzzyqwert")
    check("an impossible word is left alone",
          not invented.changed and invented.word == "xyzzyqwert",
          invented.word)
    short = lexicon.correct("et")
    check("a two-letter word is never rewritten",
          short.word.lower() == "et", short.word)
    check("very short words are below the correction floor",
          lexicon.MIN_CORRECT_LENGTH >= 3,
          f"floor {lexicon.MIN_CORRECT_LENGTH}")

    print("\nre-segmentation joins what OCR split")
    check("annunti + ate -> annuntiáte",
          lexicon.resegment(["annunti", "ate"]) == ["annuntiate"],
          str(lexicon.resegment(["annunti", "ate"])))
    check("me + a -> mea",
          lexicon.resegment(["me", "a"]) == ["mea"],
          str(lexicon.resegment(["me", "a"])))
    # Two solid words must survive: joining them would invent a compound.
    pair = lexicon.resegment(["dominus", "noster"])
    check("two whole words are not joined", pair == ["dominus", "noster"],
          str(pair))

    print("\nsyllable-boundary joins - the commonest OCR word error")
    for left, right, expect in (("voca", "tur", True), ("e", "orum", True),
                                ("servi", "ent", True),
                                ("dominus", "noster", False),
                                ("in", "terris", False)):
        check(f"{left}|{right} lands on a syllable boundary: {expect}",
              lexicon.splits_on_syllable(left, right) == expect)

    print("\nthe Euouae is not swallowed")
    # E u o u a e - six one-letter words. `eu`, `ou` and `ae` are all real
    # entries, so an unguarded merge eats the psalm-tone ending.
    euouae = ["e", "u", "o", "u", "a", "e"]
    check("six single letters stay six words",
          lexicon.resegment(euouae) == euouae,
          str(lexicon.resegment(euouae)))

    print("\nan OCR'd `m` is restored")
    # Measured on the samples: `m` comes back as `ln` twelve times, `nl`
    # four - the vertical strokes read as separate letters.
    result = lexicon.correct("holnineln")
    check("holnineln -> hóminem", result.word == "hóminem",
          f"{result.word} (distance {result.distance})")
    check("`rn` is left alone, since Latin really contains it",
          "rn" not in lexicon.M_CONFUSIONS
          and lexicon.correct("aeternum").word == "aetérnum",
          lexicon.correct("aeternum").word)

    print("\ncorrections are idempotent")
    once = lexicon.correct("vidfstis").word
    twice = lexicon.correct(once).word
    check("correcting twice changes nothing further", once == twice,
          f"{once} -> {twice}")

    print("\nsyllables divide the way the Antiphonale divides them")
    # The books this pipeline reads close the syllable on the first
    # consonant of a cluster; the wider corpus opens it. Building the
    # lexicon from the corpus-wide majority divided these words against the
    # very pages being scanned, and cost 1.7 points of syllable accuracy.
    # See the note in scripts/build_lexicon.py.
    entries = lexicon._load()
    for word, wanted in (("omnes", ["om", "nes"]),
                         ("omnis", ["om", "nis"]),
                         ("sicut", ["sic", "ut"]),
                         ("magnus", ["mag", "nus"]),
                         ("signum", ["sig", "num"])):
        entry = entries.get(lexicon.key_of(word))
        got = entry["s"] if entry else None
        check(f"{word} divides {'-'.join(wanted)}",
              got is not None
              and [s.lower() for s in got] == wanted,
              str(got))
    # And the spelling must NOT have come from the Antiphonale with it:
    # its chants open on a decorated initial, so ITS commonest forms are
    # `EC-ce` and `DI-xit`, which are not the dictionary spellings.
    ecce = entries.get(lexicon.key_of("ecce"))
    check("a decorated initial did not become the word's spelling",
          ecce is not None and ecce["w"] != "ECce"
          and not ecce["w"].isupper(),
          ecce["w"] if ecce else "missing")
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"lexicon verified — {lexicon.size():,} words with accents "
          f"and syllable divisions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Measure whether each syllable carries the notes the page gives it.

This is the number a transcription actually lives or dies by, and until now
it was the one thing not measured. Note accuracy says the right notes were
found somewhere on the page; word accuracy says the text was read. Neither
says the two were joined correctly - and a chant whose every note and every
letter is right, but whose syllables carry each other's notes, is useless.

Three numbers, because three different things go wrong:

  SYLLABLES     did the text divide where the page divides it? Scored by
                aligning the syllable sequences on their text alone.
  NOTES         of the syllables we did find, how many carry exactly the
                notes gold gives them?
  BOTH          the fraction of gold syllables that are present AND carry
                the right notes. This is the headline.

Gold and the draft are read through the same parser, so a difference is a
real disagreement rather than a spelling of one.

The scorer is self-checked: scoring gold against itself must give 100%, and
the script refuses to report anything if it does not.

Usage:
    python scripts/evaluate_alignment.py
    python scripts/evaluate_alignment.py --samples work/samples/corpus --limit 40
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from pipeline import lyrics as lyrics_mod  # noqa: E402
from pipeline import preprocess, staffread  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = PROJECT_ROOT / "work" / "samples" / "eval"



def _strip_markup(body: str) -> str:
    """Remove <i>, <c> and [brace] markup - but only OUTSIDE the notation.

    A plain regex cannot do this. GABC writes the ascending and descending
    liquescents as `<` and `>` INSIDE the parentheses - `nunc(eeo<d~)` - so
    `<[^>]*>` matches from that `<` to the next `>` in a genuine tag and
    swallows everything between, including the chant's text. Measured, that
    reduced chant 4479 from a full antiphon to two syllables and 15748 to
    seven, and every liquescent chant was undercounted the same way.
    """
    # Three tags carry something that is not sung, so their CONTENT goes
    # too, not just the tag. `<v>` is verbatim TeX handed to the typesetter
    # - by far its commonest content is `\greheightstar`, the macro for the
    # printed asterisk - and `<alt>` is an above-staff direction to the
    # singers (`Schola`, `Choir`). Left in, these become gold "syllables"
    # that no reading of the page could ever produce, and the transcription
    # is marked wrong for not inventing them.
    #
    # `<sp>` is listed for completeness and costs nothing either way: its
    # contents are symbols (`V/`, `R/`, `*`, `+`) which fold to empty and
    # are dropped already.
    #
    # The others are kept, because they wrap REAL sung text: `<i>` a rubric,
    # `<b>`/`<e>`/`<sc>` emphasis on ordinary words, and `<eu>` the whole
    # euouae with its own notes inside.
    body = re.sub(r"<(v|alt|sp)>.*?</\1>", " ", body, flags=re.S | re.I)

    out = []
    depth = 0
    index = 0
    while index < len(body):
        ch = body[index]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and ch in "<[":
            close = ">" if ch == "<" else "]"
            end = body.find(close, index)
            if end != -1:
                out.append(" ")
                index = end + 1
                continue
        out.append(ch)
        index += 1
    return "".join(out)


def fold(text: str) -> str:
    """Syllable text reduced to what identifies it: letters, no accents."""
    plain = "".join(
        c for c in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(c)
    )
    return "".join(c for c in plain if c.isalpha()).lower()


def units(source: str) -> list[tuple[str, str]]:
    """(syllable, notation) for every sung syllable, in order.

    Only syllables that carry text are kept. A group with no text is a bar
    or a stand-alone neume; those are scored separately, by
    scripts/evaluate_reading.py, and counting them here would conflate
    where a bar sits with which notes a syllable holds.
    """
    body = _strip_markup(source.split("%%", 1)[-1])
    out: list[tuple[str, str]] = []
    pending = ""
    depth = 0
    notation = ""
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
                    out.append((text, notation.strip()))
                continue
        if depth:
            notation += ch
        else:
            pending += ch
    return out


def notes_only(notation: str) -> str:
    """The sung pitches in a notation group, stripped of ornament.

    Rhythm marks, episemata and cuts do not change which notes a syllable
    carries, and scoring them here would mix two questions. Case is kept:
    a diamond is a different note from a square.
    """
    cleaned = re.sub(r"\[[^\]]*\]", "", notation)
    return "".join(c for c in cleaned if c.isalpha())


def score(gold: Sequence[tuple[str, str]],
          found: Sequence[tuple[str, str]]) -> tuple[int, int, int]:
    """(syllables matched, of those with right notes, gold total)."""
    matcher = SequenceMatcher(a=[g[0] for g in gold],
                              b=[f[0] for f in found], autojunk=False)
    matched = right = 0
    for gi, fi, size in matcher.get_matching_blocks():
        for k in range(size):
            matched += 1
            if notes_only(gold[gi + k][1]) == notes_only(found[fi + k][1]):
                right += 1
    return matched, right, len(gold)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    manifest = args.samples.resolve() / "manifest.json"
    if not manifest.exists():
        print(f"no manifest at {manifest}")
        return 1
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if args.limit:
        entries = entries[:args.limit]

    # Self-check. A scorer that cannot recognise gold as identical to itself
    # is measuring its own bugs, and every number below would be noise.
    for entry in entries[:5]:
        gold_path = PROJECT_ROOT / entry["gabc_file"]
        if not gold_path.exists():
            continue
        gold = units(gold_path.read_text(encoding="utf-8"))
        matched, right, total = score(gold, gold)
        if not (matched == right == total) or total == 0:
            print(f"SCORER SELF-CHECK FAILED on {entry['chant_id']}: "
                  f"{matched}/{right}/{total}")
            return 1
    # Gold-against-itself cannot catch a parser that corrupts BOTH sides
    # equally, which is exactly what the markup bug did: it ate the chant
    # identically in gold and in the draft and still scored a clean 100%.
    # So also check that a liquescent survives the parse. Measured against
    # the old regex, this probe returns ['ec', 'ce', 'nunc'] - the tail of
    # the chant eaten - so the check has teeth.
    probe = "%%\n(c3) EC(d)ce(de) nunc(eeo<d~) <c>*</c>() tem(f)pus(h)"
    parsed = [text for text, _ in units(probe)]
    if parsed != ["ec", "ce", "nunc", "tem", "pus"]:
        print(f"SCORER SELF-CHECK FAILED: a liquescent `<` inside the "
              f"notation breaks the parse - got {parsed}")
        return 1
    print("scorer self-check: gold scores 100% against itself, and a "
          "liquescent inside the notation parses\n")

    print(f"{'chant':>7} {'incipit':<24} {'syllables':>10} {'notes':>8} "
          f"{'both':>8}")
    print("-" * 62)

    tot_matched = tot_right = tot_gold = 0
    for entry in entries:
        image = PROJECT_ROOT / entry["image"]
        gold_path = PROJECT_ROOT / entry["gabc_file"]
        if not (image.exists() and gold_path.exists()):
            continue
        gold = units(gold_path.read_text(encoding="utf-8"))
        if not gold:
            continue
        try:
            words = lyrics_mod.read_words(image) if lyrics_mod.available() else []
            readings, _ = staffread.read_page(image)
            gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            binary = preprocess.sauvola_threshold(gray)
            staves, _ = preprocess.detect_staves(binary)
            draft = (
                lyrics_mod.gabc_with_lyrics(readings, words, staves,
                                            binary=binary, image_path=image)
                if words else staffread.to_gabc_draft(readings)
            )
        except Exception as exc:                        # noqa: BLE001
            print(f"{entry['chant_id']:>7} reading failed: {exc}")
            continue

        matched, right, total = score(gold, units(draft))
        tot_matched += matched
        tot_right += right
        tot_gold += total
        print(f"{entry['chant_id']:>7} {entry['incipit'][:24]:<24} "
              f"{100*matched/total:9.1f}% {100*right/max(1,matched):7.1f}% "
              f"{100*right/total:7.1f}%")

    if not tot_gold:
        print("\nnothing measured")
        return 1
    print("\n" + "=" * 62)
    print(f"gold syllables            : {tot_gold}")
    print(f"syllables found           : {100*tot_matched/tot_gold:.1f}%")
    print(f"  of those, notes correct : {100*tot_right/max(1,tot_matched):.1f}%")
    print(f"SYLLABLES WITH RIGHT NOTES: {100*tot_right/tot_gold:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Measure the porrectus family specifically, in the finished transcription.

The porrectus is the hardest figure on the page and the one most likely to
be wrong, because its first note has NO SQUARE HEAD - it is the top-left end
of a swooping ribbon, and a head detector looking for squares cannot see it.
Everything else in the pipeline is measured in aggregate, where a figure
that appears a handful of times per chant disappears into the average. This
counts it on its own.

A porrectus is identified from the GABC by contour, which is exactly how
Gregorio decides to draw one: inside a single neume, a descent followed by
an ascent is a porrectus and nothing else. So

    porrectus          p1 > p2 < p3            e.g. hgh
    porrectus flexus   p1 > p2 < p3 > p4       e.g. hghg

A "neume" here is a maximal run of lowercase positions with nothing between
them that breaks a glyph. Gregorio breaks on `/`, `!`, spaces and bars, and
an UPPERCASE letter is a diamond, which is never part of a porrectus - so
those end a run. Ornament letters (`w` quilisma, `o` oriscus, `v` a virga's
stem, `x` a flat) hang off a note without ending the run.

Two numbers, because they answer different questions:

    RECALL     of the porrectus figures gold has, how many did we write -
               on the right syllable, with the right positions?
    PRECISION  of the porrectus figures we wrote, how many are real? A
               spurious porrectus is worse than a missing one: it invents
               a note that is not sung.

Usage:
    python scripts/evaluate_porrectus.py
    python scripts/evaluate_porrectus.py --samples work/samples/corpus --limit 40
    python scripts/evaluate_porrectus.py --show 20
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate_alignment import units                          # noqa: E402
from diagnose_alignment import read_draft                     # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = PROJECT_ROOT / "work" / "samples" / "eval"

LOWER = "abcdefghijklm"
UPPER = LOWER.upper()

# Letters and marks that hang off a note without ending its neume: the
# ornaments, the liquescent marks, the episema, the mora, the ictus, and the
# initio-debilis hyphen.
ATTACHED = set("vVwWoOsSxyrR~<>._'-")

BRACKETS = re.compile(r"\[[^\]]*\]")


def runs_of(notation: str) -> list[str]:
    """The neumes in one syllable's notation, as strings of positions.

    Everything that is not a position letter and not an attached mark ends
    the run, which is what Gregorio does when it decides where one glyph
    stops and the next begins.
    """
    text = BRACKETS.sub(" ", notation)
    runs: list[str] = []
    current = ""
    for char in text:
        if char in LOWER:
            current += char
        elif char in ATTACHED:
            continue
        else:
            # An uppercase letter is a diamond: it both ends the run and is
            # not a member of one.
            if current:
                runs.append(current)
            current = ""
    if current:
        runs.append(current)
    return runs


def figures_in(notation: str) -> list[tuple[str, str]]:
    """(kind, positions) for every porrectus-family figure in a syllable.

    The flexus is checked first and consumes four notes, so `hghg` is one
    porrectus flexus rather than a porrectus with a stray note after it.
    """
    found: list[tuple[str, str]] = []
    for run in runs_of(notation):
        index = 0
        while index + 2 < len(run) + 0:
            a, b, c = run[index], run[index + 1], run[index + 2]
            if a > b < c:
                if (index + 3 < len(run)) and run[index + 3] < c:
                    found.append(("porrectus flexus", run[index:index + 4]))
                    index += 4
                    continue
                found.append(("porrectus", run[index:index + 3]))
                index += 3
                continue
            index += 1
    return found


def why_missed(positions: str, notation: str) -> str:
    """Why a gold porrectus is not in our version of the same syllable.

    The four answers point at four different places in the pipeline, and
    without separating them the recall number says only "worse than it
    should be". The test is done on the syllable's letters with the glyph
    separators removed, so "the notes are all there" can be told apart from
    "the notes are grouped wrongly".
    """
    letters = "".join(runs_of(notation))
    if not letters:
        return "syllable has no notes"
    if positions in letters:
        # Every note is present and in order, so the only thing that can
        # have gone wrong is where the glyph boundary was drawn.
        return "split by a separator"
    # The insertion test comes BEFORE the missing-note tests, because it is
    # the more specific claim and the loose ones would swallow it: gold
    # `gfh` read as `gffh` has every note plus a duplicated `f`, but `fh`
    # is also a suffix of the figure, so a first-note-missing test asked
    # first would blame the ribbon tip for what is really a double
    # detection.
    for cut in range(1, len(positions)):
        if any(positions[:cut] + extra + positions[cut:] in letters
               for extra in LOWER):
            return "an extra note inside"
    if positions[1:] in letters:
        return "first note missing"        # the ribbon tip, with no head
    if positions[:-1] in letters:
        return "last note missing"
    return "different pitches"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--show", type=int, default=12)
    args = parser.parse_args(argv)

    manifest = args.samples.resolve() / "manifest.json"
    if not manifest.exists():
        print(f"no manifest at {manifest}")
        return 1
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if args.limit:
        entries = entries[:args.limit]

    # Self-check: gold against itself must be perfect, or the figure finder
    # is measuring its own bugs.
    probe = "%%\n(c3) a(hgh) b(hghg) c(hg/h) d(hGh) e(gh)"
    got = [k for _, notation in units(probe) for k, _ in figures_in(notation)]
    if got != ["porrectus", "porrectus flexus"]:
        print(f"SELF-CHECK FAILED: expected a porrectus and a porrectus "
              f"flexus and nothing else, got {got}")
        return 1
    print("figure finder self-check: a `/` and a diamond both break the "
          "neume, as Gregorio breaks it\n")

    gold_total: Counter = Counter()
    ours_total: Counter = Counter()
    matched: Counter = Counter()
    misses: list = []
    spurious: list = []

    print(f"{'chant':>7} {'gold':>5} {'ours':>5} {'right':>6}  incipit")
    print("-" * 60)
    for entry in entries:
        image = PROJECT_ROOT / entry["image"]
        gold_path = PROJECT_ROOT / entry["gabc_file"]
        if not (image.exists() and gold_path.exists()):
            continue
        gold = units(gold_path.read_text(encoding="utf-8"))
        if not gold:
            continue
        try:
            ours = units(read_draft(image))
        except Exception as exc:                             # noqa: BLE001
            print(f"{entry['chant_id']:>7} reading failed: {exc}")
            continue

        # Pair syllables by their text, the same way the headline metric
        # does, so a figure counts as found only when it lands on the
        # syllable that should carry it.
        matcher = SequenceMatcher(a=[g[0] for g in gold],
                                  b=[f[0] for f in ours], autojunk=False)
        pairs: dict[int, int] = {}
        for tag, g1, g2, f1, f2 in matcher.get_opcodes():
            if tag == "equal":
                for k in range(g2 - g1):
                    pairs[g1 + k] = f1 + k

        chant_gold = chant_ours = chant_right = 0
        for index, (text, notation) in enumerate(gold):
            for kind, positions in figures_in(notation):
                gold_total[kind] += 1
                chant_gold += 1
                partner = pairs.get(index)
                theirs = (figures_in(ours[partner][1])
                          if partner is not None else [])
                if (kind, positions) in theirs:
                    matched[kind] += 1
                    chant_right += 1
                else:
                    theirs_notation = (ours[partner][1]
                                       if partner is not None
                                       else "(syllable not found)")
                    reason = (why_missed(positions, theirs_notation)
                              if partner is not None
                              else "syllable not found")
                    misses.append((entry["chant_id"], text, kind, positions,
                                   theirs_notation, reason))
        for index, (text, notation) in enumerate(ours):
            for kind, _positions in figures_in(notation):
                ours_total[kind] += 1
                chant_ours += 1
        # figures we wrote on syllables gold does not give one
        seen = {pairs[i] for i in pairs}
        for index, (text, notation) in enumerate(ours):
            ours_figs = figures_in(notation)
            if not ours_figs:
                continue
            back = [g for g, f in pairs.items() if f == index]
            gold_figs = figures_in(gold[back[0]][1]) if back else []
            for figure in ours_figs:
                if figure not in gold_figs:
                    spurious.append((entry["chant_id"], text, figure[0],
                                     figure[1],
                                     gold[back[0]][1] if back else
                                     "(no gold syllable)"))

        if chant_gold or chant_ours:
            print(f"{entry['chant_id']:>7} {chant_gold:>5} {chant_ours:>5} "
                  f"{chant_right:>6}  {entry['incipit'][:28]}")

    total_gold = sum(gold_total.values())
    total_ours = sum(ours_total.values())
    total_right = sum(matched.values())
    if not total_gold:
        print("\nno porrectus figures in this sample set")
        return 1

    print("\n" + "=" * 60)
    for kind in ("porrectus", "porrectus flexus"):
        g, o, m = gold_total[kind], ours_total[kind], matched[kind]
        if not (g or o):
            continue
        print(f"{kind:>18} : gold {g:>3}, ours {o:>3}, right {m:>3}"
              f"   recall {100 * m / g if g else 0:5.1f}%")
    print("-" * 60)
    print(f"{'ALL':>18} : gold {total_gold:>3}, ours {total_ours:>3}, "
          f"right {total_right:>3}")
    print(f"{'recall':>18} : {100 * total_right / total_gold:5.1f}%"
          f"   (of the figures the page has, how many we wrote)")
    print(f"{'precision':>18} : "
          f"{100 * total_right / total_ours if total_ours else 0:5.1f}%"
          f"   (of the figures we wrote, how many are real)")

    if misses:
        print("\nwhy the missed figures were missed:")
        for reason, count in Counter(m[5] for m in misses).most_common():
            print(f"   {reason:>22} : {count:>3}  "
                  f"({100 * count / len(misses):4.1f}% of misses)")

    if misses and args.show:
        print(f"\n--- missed ({len(misses)}) ---")
        for chant, text, kind, positions, theirs, reason in misses[:args.show]:
            print(f"{chant:>7}  {text}: gold {kind} {positions!r}  [{reason}]")
            print(f"{'':>7}  ours notation {theirs!r}")
    if spurious and args.show:
        print(f"\n--- invented ({len(spurious)}) ---")
        for chant, text, kind, positions, theirs in spurious[:args.show]:
            print(f"{chant:>7}  {text}: ours {kind} {positions!r}")
            print(f"{'':>7}  gold notation {theirs!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

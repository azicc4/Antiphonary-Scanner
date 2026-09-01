"""Build the note-kind exemplar library used by pipeline/noteshapes.py.

Every labelled sample gives free ground truth: the gold GABC says whether
each head is a quilisma, an oriscus, a virga and so on, and the rendered
PNG shows what that head looks like. Pairing the two by sequence alignment
yields thousands of labelled head patches at no annotation cost.

The output is a single PNG sprite sheet plus a JSON index. Patches are
binary, so the sheet compresses to a fraction of the raw pixels, and one
file keeps the library trivially inspectable — open it and see exactly what
the classifier is matching against.

Selection notes, both measured:

  Classes are capped only when OVERSIZED. The corpus is 87% punctum, so
  punctum needs trimming for speed; the rare kinds do not, and capping them
  is actively harmful. Capping every class at 12 dropped the virga F1 from
  77% to 22% — a loss that had nothing to do with punctum.

  The cap samples RANDOMLY. Farthest-point selection was tried and is
  wrong here: it keeps each class's most atypical members, which is the
  opposite of what a nearest-neighbour classifier wants. It cost punctum
  37 points of F1.

Usage:
    python scripts/build_note_templates.py
    python scripts/build_note_templates.py --samples work/samples/shapes \
                                           work/samples/shapes2
    python scripts/build_note_templates.py --evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import gabc as gabc_mod  # noqa: E402
from pipeline import noteshapes, preprocess, staffread  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "pipeline" / "data"
DEFAULT_SAMPLES = [
    PROJECT_ROOT / "work" / "samples" / "corpus",
    PROJECT_ROOT / "work" / "samples" / "shapes",
    PROJECT_ROOT / "work" / "samples" / "shapes2",
    PROJECT_ROOT / "work" / "samples" / "accidentals",
]

# work/samples/eval is the project's standing benchmark, reported by
# scripts/evaluate_reading.py. Training on it would make that benchmark
# measure memory instead of reading, so every chant it names is excluded
# from the exemplar library — including the few that also appear in the
# shape-rich sets.
HOLDOUT = PROJECT_ROOT / "work" / "samples" / "eval" / "manifest.json"

# Above this many exemplars a class is trimmed, for matching speed only.
# Measured: 800 costs under a point of mean F1 against keeping everything.
CLASS_CAP = 1200

# Below this many exemplars a kind is not shipped at all — too few to match
# reliably, and a bad template is worse than no template because it steals
# heads from the classes that do work.
MIN_EXEMPLARS = 8

# Nor is a kind shipped if its measured leave-one-chant-out F1 falls below
# this. The same reasoning, now evidence-based rather than a headcount: a
# class that cannot identify itself still competes for every other class's
# heads, so shipping it costs accuracy overall. The punctum cavum currently
# fails here — the hollow head is largely invisible to the note DETECTOR, so
# only 22 of ~54 gold cavum notes ever reach the classifier, and what does
# arrive is unrepresentative. Fixing that means teaching notes.py to find
# hollow heads; until then the cavum is honestly absent rather than wrong.
MIN_F1 = 0.50


def kind_of(note) -> str:
    """The gold kind of one note, in the classifier's vocabulary."""
    if note.inclinatum:
        return "inclinatum"
    if note.quilisma:
        return "quilisma"
    if note.oriscus:
        return "oriscus"
    if note.stropha:
        return "stropha"
    if note.cavum:
        return "cavum"
    if note.liquescent or note.initio_debilis:
        return "liquescent"
    return "punctum"


def holdout_ids() -> set[int]:
    """Chant ids reserved for the benchmark and kept out of training."""
    if not HOLDOUT.exists():
        return set()
    return {
        int(e["chant_id"])
        for e in json.loads(HOLDOUT.read_text(encoding="utf-8"))
    }


def collect(sample_dirs: Sequence[Path], exclude: set[int] | None = None) -> list[dict]:
    """Cut labelled head patches from every sample that has gold GABC."""
    exclude = exclude or set()
    head_w = int(round(sum(noteshapes.HEAD_WINDOW[:2]) * noteshapes.REF_SPACING))
    head_h = int(round(sum(noteshapes.HEAD_WINDOW[2:]) * noteshapes.REF_SPACING))
    stem_w = int(round(sum(noteshapes.STEM_WINDOW[:2]) * noteshapes.REF_SPACING))
    stem_h = int(round(sum(noteshapes.STEM_WINDOW[2:]) * noteshapes.REF_SPACING))

    rows: list[dict] = []
    seen: set[int] = set()
    for directory in sample_dirs:
        manifest = directory / "manifest.json"
        if not manifest.exists():
            print(f"  (no manifest in {directory.name}; skipped)")
            continue
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        for entry in entries:
            chant_id = int(entry["chant_id"])
            if chant_id in seen or chant_id in exclude:
                continue          # the sample sets overlap; label each once
            seen.add(chant_id)

            image = PROJECT_ROOT / entry["image"]
            gold_path = PROJECT_ROOT / entry["gabc_file"]
            if not (image.exists() and gold_path.exists()):
                continue
            gold_notes = list(
                gabc_mod.parse(gold_path.read_text(encoding="utf-8")).notes
            )
            gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            binary = preprocess.sauvola_threshold(gray)
            staves, _ = preprocess.detect_staves(binary)
            if not staves:
                continue
            band = noteshapes.strip_lines(binary)
            readings, _ = staffread.read_page(image)
            staff_of = {id(n): r.index for r in readings for n in r.notes}
            read_notes = [n for r in readings for n in r.notes]

            # Align on case-folded pitch: shape-blind, so the alignment
            # cannot be biased by the labels being harvested.
            matcher = SequenceMatcher(
                a=[n.pitch.lower() for n in gold_notes],
                b=[n.position.lower() for n in read_notes],
                autojunk=False,
            )
            for gi, ri, size in matcher.get_matching_blocks():
                for k in range(size):
                    gold, read = gold_notes[gi + k], read_notes[ri + k]
                    index = min(staff_of[id(read)], len(staves) - 1)
                    spacing = float(staves[index].spacing)
                    cx, cy = noteshapes.ink_centre(band, read.x, read.y, spacing)
                    head = _raw_patch(band, cx, cy, spacing,
                                      noteshapes.HEAD_WINDOW, (head_w, head_h))
                    stem = _raw_patch(band, cx, cy, spacing,
                                      noteshapes.STEM_WINDOW, (stem_w, stem_h))
                    if head is None or stem is None:
                        continue
                    rows.append({
                        "chant": chant_id,
                        "kind": kind_of(gold),
                        "virga": bool(gold.virga),
                        "head": head,
                        "stem": stem,
                    })
    return rows


def _raw_patch(band, x, y, spacing, window, size):
    """A patch as uint8, for storage. noteshapes normalises at load time."""
    left, right, up, down = window
    x0, x1 = int(round(x - left * spacing)), int(round(x + right * spacing))
    y0, y1 = int(round(y - up * spacing)), int(round(y + down * spacing))
    if x0 < 0 or y0 < 0 or x1 >= band.shape[1] or y1 >= band.shape[0]:
        return None
    crop = band[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, size, interpolation=cv2.INTER_AREA)


def normalise(patch: np.ndarray) -> np.ndarray:
    v = patch.astype(np.float32).ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return v / n if n else v


def cap(items: list, limit: int, seed: int = 12345) -> list:
    """Trim an oversized class to a representative random sample."""
    if len(items) <= limit:
        return items
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(items), limit, replace=False)
    return [items[i] for i in sorted(picks)]


def evaluate(rows: list[dict]) -> dict:
    """Leave-one-chant-out F1 per kind — the number that goes in the file.

    Templates built from a chant and then tested on it would score near
    perfectly and mean nothing, so each chant is scored using only the
    other chants' exemplars.
    """
    kinds = [k for k, c in Counter(r["kind"] for r in rows).items()
             if c >= MIN_EXEMPLARS]
    chants = sorted({r["chant"] for r in rows})
    results = []
    for chant in chants:
        train = [r for r in rows if r["chant"] != chant]
        test = [r for r in rows if r["chant"] == chant]
        if not test:
            continue
        head_by = {}
        for kind in kinds:
            group = cap([r for r in train if r["kind"] == kind], CLASS_CAP)
            if group:
                head_by[kind] = np.array([normalise(r["head"]) for r in group])
        stem_by = {}
        for label, want in (("virga", True), ("plain", False)):
            group = cap([r for r in train if r["virga"] == want], CLASS_CAP)
            if group:
                stem_by[label] = np.array([normalise(r["stem"]) for r in group])

        H = np.array([normalise(r["head"]) for r in test])
        S = np.array([normalise(r["stem"]) for r in test])
        head_scores = {k: (H @ v.T).max(axis=1) for k, v in head_by.items()}
        stem_scores = {k: (S @ v.T).max(axis=1) for k, v in stem_by.items()}
        for i, r in enumerate(test):
            best = max(head_scores, key=lambda k: head_scores[k][i])
            delta = 0.0
            if "virga" in stem_scores and "plain" in stem_scores:
                delta = stem_scores["virga"][i] - stem_scores["plain"][i]
            results.append((r["kind"], best, r["virga"], delta))

    report = {}
    for kind in kinds:
        tp = sum(1 for t, b, *_ in results if t == kind == b)
        fp = sum(1 for t, b, *_ in results if b == kind and t != kind)
        fn = sum(1 for t, b, *_ in results if t == kind and b != kind)
        report[kind] = {
            "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 3),
            "precision": round(tp / max(1, tp + fp), 3),
            "recall": round(tp / max(1, tp + fn), 3),
            "n": tp + fn,
        }
    # Fit the stem margin rather than believing any margin at all. A false
    # virga writes a `v` the page does not carry, so precision matters as
    # much as recall here.
    best = (0.0, 0.0, 0.0, 0.0)
    for step in range(0, 40):
        threshold = step / 200.0
        tp = sum(1 for *_, v, d in results if v and d > threshold)
        fp = sum(1 for *_, v, d in results if not v and d > threshold)
        fn = sum(1 for *_, v, d in results if v and d <= threshold)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[0]:
            best = (f1, threshold, tp / max(1, tp + fp), tp / max(1, tp + fn))
    f1, threshold, precision, recall = best
    report["virga(stem)"] = {
        "f1": round(f1, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "n": sum(1 for *_, v, _ in results if v),
        "threshold": round(threshold, 3),
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, nargs="*", default=None)
    parser.add_argument(
        "--keep-weak", action="store_true",
        help="ship kinds that scored below the F1 floor (diagnostic only)",
    )
    args = parser.parse_args(argv)

    dirs = [d.resolve() for d in (args.samples or DEFAULT_SAMPLES)]
    reserved = holdout_ids() if not args.samples else set()
    print(f"collecting labelled heads from {len(dirs)} sample folder(s)")
    if reserved:
        print(f"  holding out {len(reserved)} benchmark chant(s) from training")
    rows = collect(dirs, reserved)
    if not rows:
        print("no labelled heads found — fetch samples first")
        return 1

    tally = Counter(r["kind"] for r in rows)
    n_virga = sum(1 for r in rows if r["virga"])
    chants = len({r["chant"] for r in rows})
    print(f"\n{len(rows)} heads from {chants} chants")
    for kind, count in tally.most_common():
        mark = "" if count >= MIN_EXEMPLARS else "   (too few — not shipped)"
        print(f"   {kind:<12} {count:>5}{mark}")
    print(f"   {'virga (stem)':<12} {n_virga:>5}")

    # Scoring is not optional: it decides what ships. A kind that cannot
    # identify itself would still compete for every other kind's heads.
    print("\nleave-one-chant-out scoring…")
    report = evaluate(rows)
    print(f"\n   {'kind':<14} {'F1':>7} {'prec':>7} {'recall':>7} {'n':>6}")
    for kind, r in sorted(report.items(), key=lambda kv: -kv[1]["f1"]):
        floor = kind != "virga(stem)" and r["f1"] < MIN_F1
        note = "   <- below F1 floor, not shipped" if floor else ""
        print(f"   {kind:<14} {100*r['f1']:>6.1f}% {100*r['precision']:>6.1f}% "
              f"{100*r['recall']:>6.1f}% {r['n']:>6}{note}")

    # --- write the sprite sheet ------------------------------------------
    kinds = [
        k for k, c in tally.items()
        if c >= MIN_EXEMPLARS
        and (args.keep_weak or report.get(k, {}).get("f1", 0.0) >= MIN_F1)
    ]
    head_groups = {k: cap([r for r in rows if r["kind"] == k], CLASS_CAP)
                   for k in kinds}
    stem_groups = {
        "virga": cap([r for r in rows if r["virga"]], CLASS_CAP),
        "plain": cap([r for r in rows if not r["virga"]], CLASS_CAP),
    }

    head_h, head_w = rows[0]["head"].shape
    stem_h, stem_w = rows[0]["stem"].shape
    total = (sum(len(v) for v in head_groups.values()) * head_h
             + sum(len(v) for v in stem_groups.values()) * stem_h)
    sheet = np.zeros((total, max(head_w, stem_w)), np.uint8)

    meta: dict = {
        "head_size": [head_w, head_h],
        "stem_size": [stem_w, stem_h],
        "head": {}, "stem": {},
        "built_from_chants": chants,
        "measured": report,
        "stem_threshold": report.get("virga(stem)", {}).get("threshold", 0.0),
    }
    row = 0
    for kind, group in head_groups.items():
        meta["head"][kind] = {"row": row, "count": len(group)}
        for r in group:
            sheet[row:row + head_h, 0:head_w] = r["head"]
            row += head_h
    for label, group in stem_groups.items():
        meta["stem"][label] = {"row": row, "count": len(group)}
        for r in group:
            sheet[row:row + stem_h, 0:stem_w] = r["stem"]
            row += stem_h

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(noteshapes.TEMPLATE_IMAGE), sheet)
    noteshapes.TEMPLATE_META.write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    size_kb = noteshapes.TEMPLATE_IMAGE.stat().st_size / 1024
    print(f"\nwrote {noteshapes.TEMPLATE_IMAGE.name} "
          f"({sheet.shape[1]}x{sheet.shape[0]}, {size_kb:.0f} KB)")
    print(f"      {noteshapes.TEMPLATE_META.name}")
    print("kinds shipped: " + ", ".join(sorted(head_groups)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

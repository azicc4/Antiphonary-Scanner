"""Build templates for the flat, natural and sharp signs.

Gold gives two exact facts about every accidental: the staff POSITION it
stands on (its own letter) and which note it precedes. Aligning the real
notes - gold's notes minus the accidentals, since only real notes are
drawn as heads - gives that following note's x, and the accidental is the
ink just left of it at the known height. That is enough to cut a patch
without hand-labelling anything.

Each kind's threshold is then FITTED rather than assumed: the script
sweeps it against the labelled positions and keeps the value with the best
F1, so a kind with few or inconsistent examples ends up strict rather than
noisy. A kind that cannot reach a usable score is not shipped at all - a
bad template is worse than none, because it invents accidentals that
silently transpose everything after them.

Usage:
    python scripts/build_accidental_templates.py
    python scripts/build_accidental_templates.py --samples work/samples/shapes
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import accidentals as acc_mod  # noqa: E402
from pipeline import gabc as gabc_mod  # noqa: E402
from pipeline import notes as notes_mod  # noqa: E402
from pipeline import noteshapes, preprocess, staffread  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "pipeline" / "data"
DEFAULT_SAMPLES = [
    PROJECT_ROOT / "work" / "samples" / "accidentals",
    PROJECT_ROOT / "work" / "samples" / "shapes",
    PROJECT_ROOT / "work" / "samples" / "shapes2",
]
HOLDOUT = PROJECT_ROOT / "work" / "samples" / "eval" / "manifest.json"

KIND_OF = {"x": "flat", "y": "natural", "#": "sharp"}

# A kind needs at least this many clean examples, and must reach at least
# this F1 when its threshold is swept, before it is shipped.
MIN_EXAMPLES = 4
MIN_F1 = 0.55

# A false accidental is worse than a missing one: it transposes every
# following note on its position. Prefer thresholds that clear this.
MIN_PRECISION = 0.85

# Floor for a kind shown as a suggestion rather than applied.
MIN_SUGGEST_PRECISION = 0.30


def holdout_ids() -> set[int]:
    if not HOLDOUT.exists():
        return set()
    return {int(e["chant_id"])
            for e in json.loads(HOLDOUT.read_text(encoding="utf-8"))}


def locate(entry) -> list[dict]:
    """Every accidental in one sample, with the patch around it."""
    image = PROJECT_ROOT / entry["image"]
    gold_path = PROJECT_ROOT / entry["gabc_file"]
    if not (image.exists() and gold_path.exists()):
        return []
    score = gabc_mod.parse(gold_path.read_text(encoding="utf-8"))
    gold_all = list(score.notes)
    if not any(n.accidental for n in gold_all):
        return []

    gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return []
    binary = preprocess.sauvola_threshold(gray)
    staves, _ = preprocess.detect_staves(binary)
    if not staves:
        return []
    # Cut from ink with the staff lines removed. Left in, a ruled line runs
    # straight through the sign and the connected component swallows it -
    # the first build produced a 62px-wide "flat" at a 32px reference
    # spacing, which was mostly staff line.
    band = noteshapes.strip_lines(binary)
    readings, _ = staffread.read_page(image)
    staff_of = {id(n): r.index for r in readings for n in r.notes}
    read = [n for r in readings for n in r.notes]

    real = [n for n in gold_all if not n.accidental]
    real_index, r = {}, 0
    for i, note in enumerate(gold_all):
        if not note.accidental:
            real_index[i] = r
            r += 1

    matcher = SequenceMatcher(
        a=[n.pitch.lower() for n in real],
        b=[n.position.lower() for n in read], autojunk=False,
    )
    aligned = {}
    for gi, ri, size in matcher.get_matching_blocks():
        for k in range(size):
            aligned[gi + k] = read[ri + k]

    out = []
    for i, note in enumerate(gold_all):
        if not note.accidental:
            continue
        follower = None
        for j in range(i + 1, len(gold_all)):
            if j in real_index and real_index[j] in aligned:
                follower = aligned[real_index[j]]
                break
        if follower is None:
            continue
        staff = staves[min(staff_of[id(follower)], len(staves) - 1)]
        spacing = float(staff.spacing)
        y = notes_mod.y_for_position(note.pitch, staff.line_y, spacing)

        # The sign sits between the previous glyph and this note. Take the
        # ink component in that window whose centre is nearest the height
        # the accidental names.
        x0 = max(0, int(follower.x - 2.0 * spacing))
        x1 = max(x0 + 4, int(follower.x - 0.15 * spacing))
        y0 = max(0, int(y - 1.5 * spacing))
        y1 = min(binary.shape[0], int(y + 1.5 * spacing))
        window = (band[y0:y1, x0:x1] > 0).astype(np.uint8)
        if window.size == 0 or not window.any():
            continue
        count, _, stats, centroids = cv2.connectedComponentsWithStats(window, 8)
        best = None
        for label in range(1, count):
            bx, by, bw, bh, area = stats[label]
            if area < 0.05 * spacing * spacing:
                continue
            # Size sanity. Picking purely by nearest centroid grabbed the
            # thin vertical stem of a neighbouring neume instead of the sign:
            # a third of the located "flats" came out 3px wide, 0.09
            # spacings, and poisoned the template. An accidental is a
            # substantial glyph, never a sliver.
            if not (0.25 * spacing <= bw <= 1.1 * spacing):
                continue
            if not (0.6 * spacing <= bh <= 2.2 * spacing):
                continue
            cy = y0 + centroids[label][1]
            # The flat's bowl hangs below the line it names, so its centroid
            # sits a little low; allow that rather than demanding centring.
            offset = abs(cy - y) / spacing
            if offset > 1.1:
                continue
            # Among plausible candidates prefer the largest, which is the
            # sign itself rather than a fragment of it.
            key = (-area, offset)
            if best is None or key < best[0]:
                best = (key, bx, by, bw, bh)
        if best is None:
            continue
        _, bx, by, bw, bh = best
        out.append({
            "chant": int(entry["chant_id"]),
            "kind": KIND_OF.get(note.accidental, note.accidental),
            "binary": band,
            "box": (x0 + bx, y0 + by, bw, bh),
            "spacing": spacing,
            "line_y": list(staff.line_y),
            "named_y": y,
            "staff": staff,
            "staff_index": staff_of[id(follower)],
        })
    return out


def normalise(band, box, spacing) -> np.ndarray:
    """Crop the sign and scale it to the reference staff spacing."""
    x, y, w, h = box
    pad = max(1, int(0.06 * spacing))
    crop = band[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    scale = acc_mod.REF_SPACING / spacing
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, nargs="*", default=None)
    args = parser.parse_args(argv)

    dirs = [d.resolve() for d in (args.samples or DEFAULT_SAMPLES)]
    reserved = holdout_ids() if not args.samples else set()
    if reserved:
        print(f"holding out {len(reserved)} benchmark chant(s) from training")

    found = []
    seen = set()
    for directory in dirs:
        manifest = directory / "manifest.json"
        if not manifest.exists():
            print(f"  (no manifest in {directory.name}; skipped)")
            continue
        for entry in json.loads(manifest.read_text(encoding="utf-8")):
            cid = int(entry["chant_id"])
            if cid in seen or cid in reserved:
                continue
            seen.add(cid)
            found.extend(locate(entry))

    by_kind = defaultdict(list)
    for item in found:
        by_kind[item["kind"]].append(item)

    # Negatives: patches cut at real note heads, from the same pages. A
    # flat's bowl-and-stem correlates with a virga's head-and-stem, so the
    # sign has to out-score a head on the same pixels to be believed.
    negatives = []
    for directory in dirs:
        manifest = directory / "manifest.json"
        if not manifest.exists():
            continue
        for entry in json.loads(manifest.read_text(encoding="utf-8"))[:14]:
            cid = int(entry["chant_id"])
            if cid in reserved:
                continue
            image = PROJECT_ROOT / entry["image"]
            gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            binary = preprocess.sauvola_threshold(gray)
            staves, _ = preprocess.detect_staves(binary)
            if not staves:
                continue
            band = noteshapes.strip_lines(binary)
            readings, _ = staffread.read_page(image)
            for reading in readings:
                if reading.index >= len(staves):
                    continue
                spacing = float(staves[reading.index].spacing)
                for note in reading.notes[::3]:
                    negatives.append({"binary": band, "spacing": spacing,
                                      "x": note.x, "y": note.y})
    print(f"cut {len(negatives)} negative patches at note heads")

    print(f"\nlocated {len(found)} accidental(s) across {len(seen)} chant(s)")
    for kind, items in sorted(by_kind.items()):
        print(f"   {kind:<9} {len(items):>4}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"ref_spacing": acc_mod.REF_SPACING, "kinds": {}}

    for kind, items in sorted(by_kind.items()):
        if len(items) < MIN_EXAMPLES:
            print(f"\n{kind}: only {len(items)} example(s) — not shipped")
            continue

        patches = [normalise(i["binary"], i["box"], i["spacing"]) for i in items]
        height = int(np.median([p.shape[0] for p in patches]))
        width = int(np.median([p.shape[1] for p in patches]))
        height, width = max(6, height), max(4, width)
        resized = [cv2.resize(p, (width, height), interpolation=cv2.INTER_AREA)
                   for p in patches]
        # Store every example, stacked vertically, rather than one median.
        # A median blurs a glyph whose printed width varies, and against a
        # blurred flat the true signs and the false ones score alike.
        sheet = np.vstack(resized)

        # Where inside the patch does the named position sit? Averaged over
        # the examples, because a flat's bowl hangs below its own line.
        anchors = []
        for item, patch in zip(items, patches):
            _, by, _, bh = item["box"]
            if bh:
                anchors.append((item["named_y"] - by) / bh)
        anchor = float(np.clip(np.median(anchors), 0.0, 1.0)) if anchors else 0.5

        out_path = DATA_DIR / f"accidental_{kind}.png"
        cv2.imwrite(str(out_path), sheet)

        neg_patches = []
        for neg in negatives[:160]:
            sp = neg["spacing"]
            scale = acc_mod.REF_SPACING / sp
            half_w = (width / scale) / 2.0
            half_h = (height / scale) / 2.0
            nx0, nx1 = int(neg["x"] - half_w), int(neg["x"] + half_w)
            ny0, ny1 = int(neg["y"] - half_h), int(neg["y"] + half_h)
            if nx0 < 0 or ny0 < 0:
                continue
            if ny1 >= neg["binary"].shape[0] or nx1 >= neg["binary"].shape[1]:
                continue
            crop = neg["binary"][ny0:ny1, nx0:nx1]
            if crop.size == 0:
                continue
            neg_patches.append(
                cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA))
        neg_path = DATA_DIR / f"accidental_{kind}_neg.png"
        if neg_patches:
            cv2.imwrite(str(neg_path), np.vstack(neg_patches))
        meta["kinds"][kind] = {
            "file": out_path.name,
            "anchor": round(anchor, 3),
            "threshold": acc_mod.DEFAULT_THRESHOLD,
            "examples": len(resized),
            "negatives": None,   # measured harmful; see accidentals.py
            "n_negatives": len(neg_patches),
            "size": [width, height],
        }
        print(f"\n{kind}: template {width}x{height} from {len(items)} example(s), "
              f"anchor {anchor:.2f}")

    acc_mod.TEMPLATE_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    acc_mod._templates = None          # drop the cache; templates just changed

    # --- fit each kind's threshold ---------------------------------------
    # An assumed threshold is the difference between reading accidentals and
    # inventing them, and inventing one silently transposes every following
    # note on that position until the next bar. So sweep it against the
    # located signs and keep the best F1 per kind.
    print("\nfitting thresholds against the located signs")
    truth = defaultdict(list)
    for item in found:
        truth[(item["chant"], item["staff_index"])].append(item)

    pages = {}
    for directory in dirs:
        manifest = directory / "manifest.json"
        if not manifest.exists():
            continue
        for entry in json.loads(manifest.read_text(encoding="utf-8")):
            cid = int(entry["chant_id"])
            if cid in reserved or not any(k[0] == cid for k in truth):
                continue
            pages[cid] = entry

    scored = defaultdict(list)     # kind -> [(score, is_real)]
    for cid, entry in pages.items():
        image = PROJECT_ROOT / entry["image"]
        gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        binary = preprocess.sauvola_threshold(gray)
        staves, _ = preprocess.detect_staves(binary)
        band = noteshapes.strip_lines(binary)
        readings, _ = staffread.read_page(image)
        for reading in readings:
            if reading.index >= len(staves):
                continue
            staff = staves[reading.index]
            spacing = float(staff.spacing)
            left, right = staffread.staff_extent(binary, staff)
            # No head exclusion: the head detector claims the accidental
            # glyph itself, so filtering by head proximity deletes the true
            # positives. Precision comes from the threshold instead.
            hits = acc_mod.find_on_staff(band, staff, left, right)
            hits = acc_mod.keep_in_context(hits, reading.notes, spacing,
                                           clef=reading.clef)
            real = truth.get((cid, reading.index), [])
            # Each real sign may be claimed by at most one hit, or several
            # detections of the same flat all count as separate successes
            # and recall runs over 100%.
            for hit in hits:
                match = None
                for index, r in enumerate(real):
                    if r["kind"] != hit.kind:
                        continue
                    if (abs(hit.x - (r["box"][0] + r["box"][2] / 2)) < 0.9 * spacing
                            and abs(hit.y - r["named_y"]) < 1.1 * spacing):
                        match = (cid, reading.index, index)
                        break
                scored[hit.kind].append((hit.score, match))

    total_by_kind = defaultdict(int)
    for item in found:
        total_by_kind[item["kind"]] += 1

    print(f"\n   {'kind':<9} {'threshold':>10} {'F1':>7} {'prec':>7} "
          f"{'recall':>7} {'n':>5}")
    keep = {}
    for kind in sorted(meta["kinds"]):
        rows = scored.get(kind, [])
        total = total_by_kind[kind]
        # The costs here are asymmetric. A missed accidental loses one piece
        # of information; a FALSE one silently transposes every following
        # note on that position until the next bar line, and the reader has
        # no way to tell. So take the best F1 among thresholds that clear a
        # precision floor, and only fall back to raw best F1 if none do.
        best = (0.0, acc_mod.DEFAULT_THRESHOLD, 0.0, 0.0)
        precise = None
        for step in range(1, 80, 1):
            threshold = step / 100.0
            above = [(s, m) for s, m in rows if s >= threshold]
            hit_signs = {m for _, m in above if m is not None}
            tp = len(hit_signs)          # distinct real signs found
            fp = sum(1 for _, m in above if m is None)
            precision = len(above) and tp / max(1, len(above))
            recall = tp / max(1, total)
            f1 = 2 * precision * recall / max(1e-9, precision + recall)
            if f1 > best[0]:
                best = (f1, threshold, precision, recall)
            if precision >= MIN_PRECISION and tp and (precise is None or f1 > precise[0]):
                precise = (f1, threshold, precision, recall)
        # Prefer a precise threshold; if none clears the auto floor, fall
        # back to the best threshold that is at least suggestion-quality;
        # only then to raw best F1.
        usable = None
        for step in range(40, 99, 1):
            t = step / 100.0
            above = [(sc, m) for sc, m in rows if sc >= t]
            if not above:
                continue
            signs = {m for _, m in above if m is not None}
            pr = len(signs) / len(above)
            rc = len(signs) / max(1, total)
            ff = 2 * pr * rc / max(1e-9, pr + rc)
            if pr >= MIN_SUGGEST_PRECISION and (usable is None or ff > usable[0]):
                usable = (ff, t, pr, rc)
        f1, threshold, precision, recall = precise or usable or best
        # A kind good enough to write into the GABC is applied
        # automatically. A kind that FINDS the signs but cannot be trusted
        # about which are real is still worth surfacing - the viewer is a
        # human-in-the-loop tool - so it ships as a suggestion instead, and
        # never touches the transcription.
        auto = f1 >= MIN_F1 and precision >= 0.60
        # A suggestion still has to be worth reading. At its best-F1
        # threshold the flat found 89% of the signs but marked 35 places on
        # a page that holds three - that is noise wearing a label, so a
        # suggestion must also be right often enough to be worth checking.
        suggest = not auto and recall >= 0.40 and precision >= MIN_SUGGEST_PRECISION
        flag = ("" if auto else
                "   <- suggestion only, not written to GABC" if suggest else
                "   <- not shipped")
        print(f"   {kind:<9} {threshold:>10.2f} {100*f1:>6.1f}% {100*precision:>6.1f}% "
              f"{100*recall:>6.1f}% {total:>5}{flag}")
        if auto or suggest:
            entry = dict(meta["kinds"][kind])
            entry["threshold"] = round(threshold, 2)
            entry["auto_apply"] = bool(auto)
            entry["measured"] = {
                "f1": round(f1, 3),
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "n": total,
            }
            keep[kind] = entry

    meta["kinds"] = keep
    acc_mod.TEMPLATE_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    acc_mod._templates = None
    print(f"\nwrote {acc_mod.TEMPLATE_META.name}")
    print("kinds shipped: " + (", ".join(sorted(keep)) or "none"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build a validation set of rendered chant images with known-correct GABC.

GregoBase renders every chant it holds and exposes the result at
``download.php?id=N&format=png``. Pairing that image with the GABC we already
imported gives an exact ground truth: feed the image to the recogniser, and any
difference from the stored GABC is a real error rather than a judgement call.

Using real renderings rather than photographs isolates the recognition problem
from the photography problem — if the model cannot read a clean render, no
amount of preprocessing will save it on a phone photo.

The images are cached under ``work/samples/gregobase/`` and never re-fetched,
so repeated evaluation runs cost nothing and do not hammer the site.

Usage:
    python scripts/fetch_gregobase_samples.py --count 10
    python scripts/fetch_gregobase_samples.py --count 20 --office-part an --seed 7
    python scripts/fetch_gregobase_samples.py --ids 16757,7420
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import store  # noqa: E402
from pipeline import gabc as gabc_mod  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "work" / "samples" / "gregobase"
DOWNLOAD_URL = "https://gregobase.selapa.net/download.php?id={id}&format={fmt}"

USER_AGENT = (
    "AntiphonaryScanner/0.1 (local research tool; caches aggressively, "
    "one request per chant)"
)
REQUEST_DELAY = 1.0   # seconds between fetches — deliberately unhurried

# Note kinds a sample set can be selected to be rich in.
SHAPE_ATTRS = ("virga", "quilisma", "oriscus", "stropha", "inclinatum",
               "initio_debilis", "cavum", "quadratus", "linea")


def fetch(url: str, timeout: int = 60) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def shape_counts(score) -> dict[str, int]:
    """How many notes of each special kind this chant carries."""
    counts: dict[str, int] = {}
    for note in score.notes:
        for attr in SHAPE_ATTRS:
            if getattr(note, attr, False):
                counts[attr] = counts.get(attr, 0) + 1
        if getattr(note, "liquescent", ""):
            counts["liquescent"] = counts.get("liquescent", 0) + 1
    return counts


def pick_rich(eligible: list[dict], count: int, wanted: Sequence[str]) -> list[dict]:
    """Choose chants that actually contain the shapes under test.

    A uniform random sample is the wrong validation set for a shape
    detector. The corpus is 86% plain punctum, so a random draw yields a
    handful of virgae and almost no oriscus — too few to tell a working
    detector from a lucky one. Select round-robin by shape instead, richest
    first, so every kind gets real representation and the rarest kinds are
    not crowded out by the commonest.
    """
    chosen: list[dict] = []
    taken: set[int] = set()
    pools = {
        shape: sorted(
            (c for c in eligible if c["shapes"].get(shape)),
            key=lambda c: -c["shapes"][shape],
        )
        for shape in wanted
    }
    while len(chosen) < count and any(pools.values()):
        for shape in wanted:
            if len(chosen) >= count:
                break
            pool = pools.get(shape) or []
            while pool:
                candidate = pool.pop(0)
                if candidate["id"] in taken:
                    continue
                taken.add(candidate["id"])
                chosen.append(candidate)
                break
    return chosen


def pick_chants(
    conn,
    count: int,
    office_part: str | None,
    seed: int,
    min_notes: int,
    max_notes: int,
    rich_in: Sequence[str] | None = None,
) -> list[dict]:
    """Choose corpus chants to validate against.

    Restricted to the Antiphonale Romanum, since that is the material this
    project actually targets, and bounded by length: a two-note fragment
    proves nothing, and a full responsory is a different problem from an
    antiphon.

    With ``rich_in``, selection targets chants carrying the named note
    shapes rather than sampling uniformly — see pick_rich.
    """
    sql = """
        SELECT DISTINCT c.id, c.incipit, c.office_part, c.mode, c.gabc
        FROM gregobase_page_index i
        JOIN gregobase_chants c ON c.id = i.chant_id
        WHERE i.source IN (6, 53)
          AND c.gabc IS NOT NULL AND c.gabc != ''
          AND (c.copyrighted IS NULL OR c.copyrighted = 0)
    """
    params: list = []
    if office_part:
        sql += " AND c.office_part = ?"
        params.append(office_part)

    rows = conn.execute(sql, params).fetchall()

    eligible: list[dict] = []
    for row in rows:
        score = gabc_mod.parse(row["gabc"])
        n_notes = len(score.notes)
        if not (min_notes <= n_notes <= max_notes):
            continue
        if score.clef is None:
            continue
        eligible.append(
            {
                "id": int(row["id"]),
                "incipit": row["incipit"] or "",
                "office_part": row["office_part"],
                "mode": row["mode"],
                "gabc": row["gabc"],
                "n_notes": n_notes,
                "n_syllables": len([s for s in score.syllables if s.text]),
                "shapes": shape_counts(score),
            }
        )

    random.Random(seed).shuffle(eligible)
    if rich_in:
        return pick_rich(eligible, count, list(rich_in))
    return eligible[:count]


def download_sample(chant: dict, out_dir: Path, force: bool = False) -> dict | None:
    """Fetch the rendered PNG for one chant; returns its manifest entry."""
    chant_id = chant["id"]
    png_path = out_dir / f"{chant_id}.png"
    gabc_path = out_dir / f"{chant_id}.gabc"
    meta_path = out_dir / f"{chant_id}.json"

    if png_path.exists() and meta_path.exists() and not force:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    try:
        png = fetch(DOWNLOAD_URL.format(id=chant_id, fmt="png"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        print(f"  {chant_id}: download failed — {exc}")
        return None

    if not png.startswith(b"\x89PNG"):
        # The site returns an HTML error page rather than a 404 for some ids.
        print(f"  {chant_id}: response was not a PNG ({len(png)} bytes); skipped")
        return None

    png_path.write_bytes(png)
    gabc_path.write_text(chant["gabc"], encoding="utf-8")

    entry = {
        "chant_id": chant_id,
        "incipit": chant["incipit"],
        "office_part": chant["office_part"],
        "mode": chant["mode"],
        "n_notes": chant["n_notes"],
        "n_syllables": chant["n_syllables"],
        "shapes": chant.get("shapes", {}),
        "image": png_path.relative_to(PROJECT_ROOT).as_posix(),
        "gabc_file": gabc_path.relative_to(PROJECT_ROOT).as_posix(),
        "source_url": DOWNLOAD_URL.format(id=chant_id, fmt="png"),
        "chant_url": f"https://gregobase.selapa.net/chant.php?id={chant_id}",
    }
    meta_path.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    return entry


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--office-part", default="an",
        help="GregoBase office-part code; 'an' is antiphon. Use '' for any.",
    )
    parser.add_argument("--seed", type=int, default=20260728)
    parser.add_argument("--min-notes", type=int, default=12)
    parser.add_argument("--max-notes", type=int, default=120)
    parser.add_argument("--ids", help="comma-separated chant ids, overriding selection")
    parser.add_argument(
        "--rich-in",
        help="comma-separated note kinds to select for, e.g. "
             "'virga,quilisma,oriscus,stropha'. Picks chants that actually "
             "contain them instead of sampling uniformly.",
    )
    parser.add_argument("--out", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--force", action="store_true", help="re-download cached samples")
    args = parser.parse_args(argv)

    # Resolve before use: manifest entries are stored project-relative, which
    # a relative --out would break.
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)

    with store.session() as conn:
        if args.ids:
            wanted = [int(x) for x in args.ids.split(",") if x.strip()]
            placeholders = ",".join("?" * len(wanted))
            rows = conn.execute(
                f"SELECT id, incipit, office_part, mode, gabc FROM gregobase_chants "
                f"WHERE id IN ({placeholders})",
                wanted,
            ).fetchall()
            chants = [
                {
                    "id": int(r["id"]), "incipit": r["incipit"] or "",
                    "office_part": r["office_part"], "mode": r["mode"],
                    "gabc": r["gabc"],
                    "n_notes": len(gabc_mod.parse(r["gabc"]).notes),
                    "n_syllables": len(
                        [s for s in gabc_mod.parse(r["gabc"]).syllables if s.text]
                    ),
                }
                for r in rows
            ]
        else:
            rich = [s.strip() for s in (args.rich_in or "").split(",") if s.strip()]
            unknown = [s for s in rich if s not in SHAPE_ATTRS]
            if unknown:
                parser.error(
                    f"unknown note kind(s): {', '.join(unknown)}. "
                    f"Known: {', '.join(SHAPE_ATTRS)}"
                )
            chants = pick_chants(
                conn, args.count, args.office_part or None,
                args.seed, args.min_notes, args.max_notes, rich,
            )

    if not chants:
        print("no eligible chants found")
        return 1

    print(f"fetching {len(chants)} rendered chant(s) -> {args.out}\n")
    entries: list[dict] = []
    for i, chant in enumerate(chants):
        entry = download_sample(chant, args.out, force=args.force)
        if entry:
            entries.append(entry)
            shapes = chant.get("shapes") or {}
            summary = " ".join(f"{k[:4]}={v}" for k, v in sorted(shapes.items()))
            print(
                f"  [{i + 1:2d}] {chant['id']:>6}  {chant['incipit'][:34]:<34} "
                f"{chant['n_notes']:>3}n  {summary}"
            )
        if i < len(chants) - 1:
            time.sleep(REQUEST_DELAY)

    manifest = args.out / "manifest.json"
    manifest.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"\n{len(entries)}/{len(chants)} samples ready")
    print(f"manifest: {manifest.relative_to(PROJECT_ROOT).as_posix()}")
    return 0 if entries else 1


if __name__ == "__main__":
    raise SystemExit(main())

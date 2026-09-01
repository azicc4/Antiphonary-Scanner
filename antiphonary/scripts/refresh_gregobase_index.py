"""Snapshot what GregoBase currently holds for Antiphonale Romanum I and II.

The imported CC0 dump under ``corpus/`` is a point-in-time copy and drifts as
other contributors upload. GregoBase publishes the authoritative per-source
listing as a plain HTML table -- one row per printed page, one list item per
chant -- so two requests are enough to learn the live state of both volumes.

Three things come out of a run:

  docs/gregobase/snapshot.json        machine-readable, and the baseline the
                                      next run diffs against
  docs/gregobase/ar{1,2}-source-N.md  the committed record you can read
  gregobase_page_index rows           any (source, page, chant) pair the live
                                      site has and the dump lacks

Nothing imported from the dump is ever deleted here. A chant that vanished from
the live listing is reported, not removed -- the dump is the licensed corpus
copy, and one HTTP response is not grounds for throwing part of it away.

Usage:
    python scripts/refresh_gregobase_index.py
    python scripts/refresh_gregobase_index.py --offline   # rebuild from the DB
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import store  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs" / "gregobase"
SNAPSHOT_PATH = DOCS_DIR / "snapshot.json"

SOURCE_URL = "https://gregobase.selapa.net/source.php?id={id}"
CHANT_URL = "https://gregobase.selapa.net/chant.php?id={id}"

# Matching scripts/fetch_gregobase_samples.py: identify ourselves, and never
# hurry. Two requests per run does not warrant anything cleverer.
USER_AGENT = "AntiphonaryScanner/0.1 (local research tool; two requests per run)"
REQUEST_DELAY = 1.0

# <tr><td>9</td><td><ul class="incipit">
#   <li class="usage-marker rb"><a href="chant.php?id=4354">Christe Fili...</a></li>
# </ul></td></tr>
#
# The page cell is captured as text rather than an integer because upstream
# stores its page column as TEXT and can hold values like "12b".
ROW_RE = re.compile(r"<tr><td>([^<]*)</td><td>(.*?)</td></tr>", re.DOTALL)
#
# Both the usage code and the incipit can be empty, and both really occur:
# AR I #18118 "Populo qui ambulabat" carries no office-part, and AR II #7646
# has no incipit at all. Neither is an error, so neither may fail the parse —
# sync_chant_todo() takes the authoritative incipit and office-part from
# gregobase_chants anyway.
ITEM_RE = re.compile(
    r'<li class="usage-marker\s*(\w*)"><a href="chant\.php\?id=(\d+)">(.*?)</a></li>',
    re.DOTALL,
)
TITLE_RE = re.compile(r"<h2>(.*?)</h2>", re.DOTALL)
LINK_RE = re.compile(r"chant\.php\?id=\d+")


def fetch(url: str, timeout: int = 60) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def page_number(page_raw: str) -> int | None:
    """The leading integer of a page cell, or None if it has none."""
    match = re.match(r"\s*(\d+)", page_raw)
    return int(match.group(1)) if match else None


def parse_source_page(text: str) -> tuple[str, list[dict]]:
    """Pull the title and every (page, chant) entry out of a source listing."""
    title_match = TITLE_RE.search(text)
    title = html.unescape(title_match.group(1)).strip() if title_match else ""

    entries: list[dict] = []
    for page_raw, cell in ROW_RE.findall(text):
        page_raw = html.unescape(page_raw).strip()
        if page_raw.lower() == "page":  # the header row
            continue
        for sequence, (usage, chant_id, incipit) in enumerate(ITEM_RE.findall(cell), 1):
            entries.append(
                {
                    "page_raw": page_raw,
                    "page": page_number(page_raw),
                    "sequence": sequence,
                    "chant_id": int(chant_id),
                    "usage": usage or None,
                    "incipit": html.unescape(incipit).strip() or None,
                }
            )

    # Every chant link on the page belongs to a listing row -- the nav bar has
    # none. So a shortfall means the markup changed under us, and the snapshot
    # would silently under-report. Fail rather than record a short list as if
    # it were the whole book.
    total_links = len(LINK_RE.findall(text))
    if len(entries) != total_links:
        raise RuntimeError(
            f"parsed {len(entries)} entries but the page has {total_links} chant "
            "links -- the GregoBase markup has changed, update ROW_RE/ITEM_RE"
        )
    return title, entries


def scrape() -> dict:
    """Fetch both source listings into a snapshot dict."""
    sources: dict[str, dict] = {}
    for index, (slug, meta) in enumerate(store.BOOKS.items()):
        source_id = meta["gregobase_source"]
        if index:
            time.sleep(REQUEST_DELAY)
        title, entries = parse_source_page(fetch(SOURCE_URL.format(id=source_id)))
        sources[str(source_id)] = {
            "book": slug,
            "title": title,
            "url": SOURCE_URL.format(id=source_id),
            "entries": entries,
        }
        print(f"  {slug}: source {source_id}, {len(entries)} entries -- {title}")
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sources": sources,
    }


def snapshot_from_db(conn) -> dict:
    """Rebuild a snapshot from the imported dump, for --offline runs."""
    sources: dict[str, dict] = {}
    for slug, meta in store.BOOKS.items():
        source_id = meta["gregobase_source"]
        rows = conn.execute(
            """
            SELECT i.page_number, i.page_raw, i.sequence, c.id, c.incipit,
                   c.office_part
            FROM gregobase_page_index i
            JOIN gregobase_chants c ON c.id = i.chant_id
            WHERE i.source = ?
            ORDER BY i.page_number, COALESCE(i.sequence, 0), c.id
            """,
            (source_id,),
        ).fetchall()
        sources[str(source_id)] = {
            "book": slug,
            "title": meta["title"],
            "url": SOURCE_URL.format(id=source_id),
            "entries": [
                {
                    "page_raw": r["page_raw"],
                    "page": r["page_number"],
                    "sequence": r["sequence"],
                    "chant_id": r["id"],
                    "usage": r["office_part"],
                    "incipit": r["incipit"],
                }
                for r in rows
            ],
        }
        print(f"  {slug}: source {source_id}, {len(rows)} entries (from the database)")
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "offline": True,
        "sources": sources,
    }


# ---------------------------------------------------------------------------
# Diffing and reconciliation
# ---------------------------------------------------------------------------


def _keyed(snapshot: dict, source_id: str) -> dict[tuple, dict]:
    entries = snapshot.get("sources", {}).get(source_id, {}).get("entries", [])
    return {(e["page_raw"], e["chant_id"]): e for e in entries}


def diff_snapshots(previous: dict | None, current: dict) -> dict[str, dict]:
    """Per source, what appeared and what disappeared since the last run."""
    report: dict[str, dict] = {}
    for source_id in current.get("sources", {}):
        now = _keyed(current, source_id)
        before = _keyed(previous, source_id) if previous else {}
        report[source_id] = {
            "added": [now[k] for k in now.keys() - before.keys()],
            "removed": [before[k] for k in before.keys() - now.keys()],
            "first_run": previous is None,
        }
    return report


def reconcile(conn, snapshot: dict) -> dict[str, dict]:
    """Insert live entries the dump-derived page index does not have.

    Two kinds of entry cannot simply be inserted, and both really occur, so
    both are returned to be reported rather than dropped:

    `unplaced` -- the listing shows no page number at all (AR II #19546
    "Homo iste"). gregobase_page_index.page_number is NOT NULL and a made-up
    page would be worse than none, so it stays out of the index.

    `uncorpused` -- the chant was uploaded after our dump was taken, so it has
    no gregobase_chants row and therefore no GABC locally. A stub row carrying
    the listed incipit and office-part goes in so the page still shows what is
    on it; re-importing the dump replaces the stub with the real thing.
    """
    new: dict[str, dict] = {}
    for source_id, block in snapshot["sources"].items():
        known = {
            (r["page_raw"], r["chant_id"])
            for r in conn.execute(
                "SELECT page_raw, chant_id FROM gregobase_page_index WHERE source = ?",
                (int(source_id),),
            )
        }
        fresh = [e for e in block["entries"] if (e["page_raw"], e["chant_id"]) not in known]
        unplaced = [e for e in fresh if e["page"] is None]
        added = [e for e in fresh if e["page"] is not None]
        conn.executemany(
            """
            INSERT OR IGNORE INTO gregobase_page_index
                (source, page_number, page_raw, chant_id, sequence)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (int(source_id), e["page"], e["page_raw"], e["chant_id"], e["sequence"])
                for e in added
            ],
        )

        have_chant = {
            r["id"]
            for r in conn.execute(
                "SELECT id FROM gregobase_chants WHERE id IN "
                "(SELECT chant_id FROM gregobase_page_index WHERE source = ?)",
                (int(source_id),),
            )
        }
        uncorpused = [e for e in block["entries"] if e["chant_id"] not in have_chant]
        conn.executemany(
            "INSERT OR IGNORE INTO gregobase_chants (id, incipit, office_part) "
            "VALUES (?, ?, ?)",
            [(e["chant_id"], e["incipit"], e["usage"]) for e in uncorpused],
        )

        new[source_id] = {
            "added": added,
            "unplaced": unplaced,
            "uncorpused": uncorpused,
        }
    return new


def stale_in_db(conn, snapshot: dict) -> dict[str, list[tuple]]:
    """Page-index rows the live listing no longer shows."""
    stale: dict[str, list[tuple]] = {}
    for source_id, block in snapshot["sources"].items():
        live = {(e["page_raw"], e["chant_id"]) for e in block["entries"]}
        rows = conn.execute(
            "SELECT page_raw, chant_id FROM gregobase_page_index WHERE source = ?",
            (int(source_id),),
        ).fetchall()
        stale[source_id] = [
            (r["page_raw"], r["chant_id"])
            for r in rows
            if (r["page_raw"], r["chant_id"]) not in live
        ]
    return stale


# ---------------------------------------------------------------------------
# The written record
# ---------------------------------------------------------------------------


def render_markdown(source_id: str, block: dict, fetched_at: str, offline: bool) -> str:
    entries = block["entries"]
    by_page: dict[str, list[dict]] = {}
    for entry in entries:
        by_page.setdefault(entry["page_raw"], []).append(entry)

    pages = [e["page"] for e in entries if e["page"] is not None]
    origin = "the imported dump" if offline else block["url"]

    lines = [
        f"# {block['title']}",
        "",
        f"GregoBase source `{source_id}` -- <{block['url']}>",
        "",
        f"- Snapshot taken: **{fetched_at}** (from {origin})",
        f"- Chants listed: **{len(entries)}** across **{len(by_page)}** printed pages",
        f"- Page range: **{min(pages) if pages else '-'}"
        f"-{max(pages) if pages else '-'}**",
        "",
        "Generated by `py scripts/refresh_gregobase_index.py` -- do not hand-edit.",
        "",
        "| Page | Usage | Chant | GregoBase |",
        "|---|---|---|---|",
    ]
    for page_raw in sorted(by_page, key=lambda p: (page_number(p) or 0, p)):
        for entry in by_page[page_raw]:
            link = CHANT_URL.format(id=entry["chant_id"])
            lines.append(
                f"| {page_raw} | {entry['usage'] or ''} | {entry['incipit'] or '—'} "
                f"| [#{entry['chant_id']}]({link}) |"
            )
    return "\n".join(lines) + "\n"


def write_docs(snapshot: dict) -> list[Path]:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    written = [SNAPSHOT_PATH]
    for source_id, block in snapshot["sources"].items():
        path = DOCS_DIR / f"{block['book']}-source-{source_id}.md"
        path.write_text(
            render_markdown(
                source_id, block, snapshot["fetched_at"], snapshot.get("offline", False)
            ),
            encoding="utf-8",
        )
        written.append(path)
    return written


# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--offline",
        action="store_true",
        help="rebuild the docs from the imported dump instead of fetching",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="write the docs but do not touch gregobase_page_index",
    )
    args = parser.parse_args(argv)

    previous = None
    if SNAPSHOT_PATH.exists():
        previous = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    with store.session() as conn:
        if args.offline:
            print("Rebuilding from the imported dump (no network).")
            snapshot = snapshot_from_db(conn)
        else:
            print("Fetching the GregoBase source listings.")
            snapshot = scrape()

        report = diff_snapshots(previous, snapshot)
        added_to_db = {} if (args.offline or args.no_db) else reconcile(conn, snapshot)
        stale = {} if args.offline else stale_in_db(conn, snapshot)

    for source_id, block in snapshot["sources"].items():
        change = report[source_id]
        print(
            f"\n{block['book']} (source {source_id}) -- {len(block['entries'])} entries"
        )
        if change["first_run"]:
            print("  no previous snapshot; this run establishes the baseline")
        else:
            print(
                f"  since last snapshot: +{len(change['added'])} "
                f"-{len(change['removed'])}"
            )
            for entry in sorted(change["added"], key=lambda e: e["page"] or 0):
                print(
                    f"    NEW  p.{entry['page_raw']:>5}  #{entry['chant_id']}  "
                    f"[{entry['usage']}]  {entry['incipit']}"
                )
            for entry in sorted(change["removed"], key=lambda e: e["page"] or 0):
                print(
                    f"    GONE p.{entry['page_raw']:>5}  #{entry['chant_id']}  "
                    f"{entry['incipit']}"
                )
        reconciled = added_to_db.get(source_id) or {}
        for entry in sorted(reconciled.get("added", []), key=lambda e: e["page"]):
            print(
                f"    +DB  p.{entry['page_raw']:>5}  #{entry['chant_id']}  "
                f"[{entry['usage'] or '--'}]  {entry['incipit'] or '(no incipit)'}"
            )
        for entry in reconciled.get("unplaced", []):
            print(
                f"    ?    #{entry['chant_id']}  {entry['incipit'] or '(no incipit)'} "
                "is listed with no page number; place it by hand with "
                f"`progress.py hole {block['book']} PAGE`"
            )
        if reconciled.get("uncorpused"):
            ids = ", ".join(f"#{e['chant_id']}" for e in reconciled["uncorpused"])
            print(
                f"    !    {len(reconciled['uncorpused'])} chant(s) newer than the "
                f"corpus dump ({ids});\n         incipit recorded, but their GABC "
                "needs `py corpus/import_gregobase.py --download`"
            )
        for page_raw, chant_id in sorted(stale.get(source_id, [])):
            print(
                f"    !    p.{page_raw:>5}  #{chant_id} is in the dump but not in "
                "the live listing (left in place)"
            )

    print()
    for path in write_docs(snapshot):
        print(f"wrote {path.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

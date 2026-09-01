"""Import the GregoBase CC0 corpus into our SQLite database.

GregoBase publishes a phpMyAdmin MySQL dump. Rather than stand up a MySQL
server, we tokenise the INSERT statements directly — the dump is plain
multi-row INSERTs and the only real difficulty is that GABC values contain
newlines, quotes and backslashes, so the value tuples cannot be split with a
regex. `iter_tuples` below is a small character-level scanner that handles it.

Running this gives us, before any OMR exists:

  * which chants each printed page of AR I and AR II should contain
  * the finished CC0 transcriptions for those that are already done
  * an incipit index to match photographed titles against

Usage:
    python corpus/import_gregobase.py [--dump PATH] [--download]
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Iterator, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import store  # noqa: E402

DUMP_URL = (
    "https://raw.githubusercontent.com/gregorio-project/GregoBase/master/"
    "gregobase_online.sql"
)
DEFAULT_DUMP = Path(__file__).resolve().parent / "gregobase_online.sql"

# Upstream column names that are not valid SQLite identifiers as written.
COLUMN_RENAMES = {"office-part": "office_part"}

# Tables we care about. Anything else in the dump is ignored.
WANTED = {
    "gregobase_chants",
    "gregobase_sources",
    "gregobase_chant_sources",
    "gregobase_tags",
    "gregobase_chant_tags",
}

INSERT_RE = re.compile(r"INSERT INTO\s+`?(\w+)`?\s*\(([^)]*)\)\s*VALUES", re.IGNORECASE)


def download_dump(dest: Path = DEFAULT_DUMP) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {DUMP_URL}")
    urllib.request.urlretrieve(DUMP_URL, dest)
    print(f"saved {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def _split_columns(raw: str) -> list[str]:
    cols = [c.strip().strip("`") for c in raw.split(",")]
    return [COLUMN_RENAMES.get(c, c) for c in cols]


def iter_tuples(text: str, start: int) -> Iterator[tuple[list[str | None], int]]:
    """Yield value tuples from a multi-row INSERT beginning at `start`.

    Scans character by character because MySQL string literals in this dump
    contain commas, parentheses, newlines and escaped quotes — all of which
    defeat a regex. Stops at the statement-terminating semicolon and returns
    the position just past it.
    """
    i, n = start, len(text)
    while i < n:
        # Find the next tuple, or the end of the statement.
        while i < n and text[i] not in "(;":
            i += 1
        if i >= n or text[i] == ";":
            return
        i += 1  # step over '('

        values: list[str | None] = []
        buf: list[str] = []
        in_string = False
        while i < n:
            ch = text[i]
            if in_string:
                if ch == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    # MySQL escapes; anything else passes through literally.
                    buf.append(
                        {"n": "\n", "t": "\t", "r": "\r", "0": "\0"}.get(nxt, nxt)
                    )
                    i += 2
                    continue
                if ch == "'":
                    # A doubled '' inside a string is a literal quote.
                    if i + 1 < n and text[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    in_string = False
                    i += 1
                    continue
                buf.append(ch)
                i += 1
                continue

            if ch == "'":
                in_string = True
                i += 1
                continue
            if ch == ",":
                values.append(_finish(buf))
                buf = []
                i += 1
                continue
            if ch == ")":
                values.append(_finish(buf))
                i += 1
                break
            buf.append(ch)
            i += 1

        yield values, i


def _finish(buf: list[str]) -> str | None:
    """Turn an accumulated token into a Python value.

    Bare NULL becomes None; everything else is kept as text and left for
    SQLite to coerce against the column's declared affinity.
    """
    text = "".join(buf)
    if text.strip().upper() == "NULL" and "'" not in text:
        return None
    return text.strip() if not text.strip().startswith(" ") else text


def parse_dump(path: Path) -> dict[str, tuple[list[str], list[list[str | None]]]]:
    """Read the dump and return {table: (columns, rows)} for wanted tables."""
    with io.open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    tables: dict[str, tuple[list[str], list[list[str | None]]]] = {}
    pos = 0
    while True:
        match = INSERT_RE.search(text, pos)
        if match is None:
            break
        table = match.group(1)
        columns = _split_columns(match.group(2))
        cursor = match.end()

        if table not in WANTED:
            pos = cursor
            continue

        rows = tables.setdefault(table, (columns, []))[1]
        last = cursor
        for values, last in iter_tuples(text, cursor):
            if len(values) != len(columns):
                # A malformed tuple means the scanner lost sync; better to know
                # than to silently store shifted columns.
                raise ValueError(
                    f"{table}: expected {len(columns)} values, got {len(values)}: "
                    f"{values[:3]}..."
                )
            rows.append(values)
        pos = last
    return tables


def decode_gabc(raw: str | None) -> tuple[str | None, bool]:
    """Decode the JSON-encoded `gabc` column into plain GABC text.

    Upstream stores this column in one of three shapes:

      "…"                              a JSON string — the ordinary case
      [["gabc", "…"], ["tex", "…"]]    segments, for chants mixing raw TeX
      (f3) A(f)ve…                     bare GABC, in some older rows

    Without decoding, every accented syllable stays as a literal ``\\u00e6``
    and line breaks stay as literal ``\\n`` — which would corrupt every
    incipit match and every lyric comparison downstream.

    Returns (decoded_text, had_tex_segments).
    """
    if raw is None or raw == "":
        return raw, False

    text = raw.strip()
    if not text.startswith(("[", '"')):
        return raw, False  # bare GABC

    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        # Malformed JSON: keep the raw value rather than lose the chant.
        return raw, False

    if isinstance(value, str):
        return value, False

    if isinstance(value, list):
        gabc_parts: list[str] = []
        other_parts: list[str] = []
        for segment in value:
            if not isinstance(segment, list) or len(segment) < 2:
                continue
            kind, content = segment[0], segment[1]
            if not isinstance(content, str):
                continue
            (gabc_parts if kind == "gabc" else other_parts).append(content)

        if gabc_parts:
            return "\n".join(gabc_parts), bool(other_parts)

        # A handful of rows carry their notation in a segment mislabelled
        # "tex" — e.g. [["tex", "(c4)euge serve bone"]]. Salvage the content
        # rather than leaving a JSON array sitting in the gabc column, where
        # downstream code would mistake it for notation.
        return ("\n".join(other_parts) or None), bool(other_parts)

    return raw, False


def load(conn, tables: dict[str, tuple[list[str], list[list[str | None]]]]) -> None:
    for table, (columns, rows) in sorted(tables.items()):
        # Only load columns our schema actually declares, so an upstream schema
        # addition does not break the import.
        known = {
            r["name"]
            for r in conn.execute(f"PRAGMA table_info({table})")
        }
        keep = [i for i, c in enumerate(columns) if c in known]
        kept_cols = [columns[i] for i in keep]
        dropped = [c for c in columns if c not in known]
        if dropped:
            print(f"  {table}: ignoring unknown column(s) {dropped}")

        if table == "gregobase_chants":
            _load_chants(conn, columns, kept_cols, keep, rows)
        else:
            store.bulk_insert(
                conn, table, kept_cols, ([row[i] for i in keep] for row in rows)
            )
        print(f"  {table}: {len(rows):,} rows")


def _load_chants(conn, columns, kept_cols, keep, rows) -> None:
    """Load chants, decoding the JSON-wrapped gabc column as we go."""
    gabc_idx = columns.index("gabc") if "gabc" in columns else None
    out_cols = list(kept_cols) + ["gabc_raw", "has_tex"]
    decoded_count = tex_count = 0

    def build():
        nonlocal decoded_count, tex_count
        for row in rows:
            values = [row[i] for i in keep]
            raw = row[gabc_idx] if gabc_idx is not None else None
            text, had_tex = decode_gabc(raw)
            if text != raw:
                decoded_count += 1
            if had_tex:
                tex_count += 1
            if gabc_idx is not None and "gabc" in kept_cols:
                values[kept_cols.index("gabc")] = text
            yield [*values, raw, 1 if had_tex else 0]

    store.bulk_insert(conn, "gregobase_chants", out_cols, build())
    print(f"    decoded {decoded_count:,} JSON-wrapped gabc values "
          f"({tex_count:,} with TeX segments)")


def build_page_index(conn) -> int:
    """Flatten chant_sources into a numeric page index.

    Upstream `page` is TEXT and can carry values like '12b' or '145-146'. We
    keep the raw value and derive the leading integer for lookups; rows with no
    leading integer are skipped rather than guessed at.
    """
    conn.execute("DELETE FROM gregobase_page_index")
    inserted = 0
    rows = conn.execute(
        "SELECT chant_id, source, page, sequence FROM gregobase_chant_sources"
    ).fetchall()
    batch = []
    for row in rows:
        raw = (row["page"] or "").strip()
        match = re.match(r"(\d+)", raw)
        if not match:
            continue
        batch.append((row["source"], int(match.group(1)), raw, row["chant_id"], row["sequence"]))
    conn.executemany(
        """
        INSERT OR REPLACE INTO gregobase_page_index
            (source, page_number, page_raw, chant_id, sequence)
        VALUES (?, ?, ?, ?, ?)
        """,
        batch,
    )
    inserted = len(batch)
    skipped = len(rows) - inserted
    print(f"  page index: {inserted:,} entries ({skipped} non-numeric pages skipped)")
    return inserted


def report(conn) -> None:
    print("\nAntiphonale Romanum coverage:")
    for slug in ("ar1", "ar2"):
        book = store.get_book(conn, slug)
        source = book["gregobase_source"]
        src = conn.execute(
            "SELECT title, year FROM gregobase_sources WHERE id = ?", (source,)
        ).fetchone()
        stats = conn.execute(
            """
            -- DISTINCT throughout: a chant indexed on several pages must not
            -- be counted once per page.
            SELECT COUNT(DISTINCT i.chant_id)                        AS chants,
                   COUNT(DISTINCT CASE WHEN c.gabc IS NOT NULL AND c.gabc != ''
                                       THEN i.chant_id END)          AS with_gabc,
                   COUNT(DISTINCT CASE WHEN c.copyrighted = 1
                                       THEN i.chant_id END)          AS copyrighted,
                   MIN(i.page_number)                                AS first_page,
                   MAX(i.page_number)                                AS last_page
            FROM gregobase_page_index i
            JOIN gregobase_chants c ON c.id = i.chant_id
            WHERE i.source = ?
            """,
            (source,),
        ).fetchone()
        title = src["title"] if src else "(source row missing)"
        print(f"\n  {slug}: {title} [source {source}]")
        print(f"    indexed chants : {stats['chants'] or 0}")
        print(f"    with GABC      : {stats['with_gabc'] or 0}")
        print(f"    copyright-held : {stats['copyrighted'] or 0}")
        if stats["first_page"]:
            print(f"    page range     : {stats['first_page']}–{stats['last_page']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    parser.add_argument(
        "--download", action="store_true", help="re-download the dump first"
    )
    args = parser.parse_args(argv)

    dump = args.dump
    if args.download or not dump.exists():
        dump = download_dump(dump)

    print(f"parsing {dump} ({dump.stat().st_size:,} bytes)")
    tables = parse_dump(dump)

    with store.session() as conn:
        print("loading:")
        load(conn, tables)
        build_page_index(conn)
        report(conn)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

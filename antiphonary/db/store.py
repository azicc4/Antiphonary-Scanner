"""SQLite access layer for the antiphonary database.

Every stage of the pipeline reads and writes through here rather than opening
the database itself, so the schema stays in one place and the .gabc files on
disk stay in step with the rows that describe them.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "db" / "antiphonary.sqlite"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
CHANTS_DIR = PROJECT_ROOT / "chants"

# The two books, and the GregoBase source ids their page indexes live under.
#
# `last_page` is an estimate, not a fact: GregoBase leaves gregobase_sources.pages
# NULL for both volumes, and AR II's page count is only ever described as "eight
# hundred pages". It is the denominator of every coverage figure, so correct it
# with `progress.py set-extent ar1 --last-page N` once you have the book open.
BOOKS = {
    "ar1": {
        "title": "Antiphonale Romanum I",
        "year": 2020,
        "gregobase_source": 53,
        "last_page": 700,
    },
    "ar2": {
        "title": "Antiphonale Romanum II",
        "year": 2009,
        "gregobase_source": 6,
        "last_page": 800,
    },
}

# book_page.status and chant_todo.state, mirroring the CHECK constraints in
# schema.sql so callers can validate before hitting the database.
PAGE_STATUSES = ("todo", "scanned", "no-chants", "done", "skipped")
CHANT_STATES = (
    "todo", "on-gregobase", "drafted", "uploaded", "verified", "discrepancy",
    "skipped",
)

# Statuses that mean the page has been dealt with, for coverage arithmetic.
PAGE_SETTLED = ("no-chants", "done", "skipped")


def connect(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Open the database, creating and initialising it if it does not exist."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _split_column_defs(body: str) -> list[str]:
    """Split a CREATE TABLE body into column/constraint definitions.

    Splits on commas at paren depth zero, so multi-line `CHECK (x IN (...))`
    definitions survive intact. Comments are stripped first.
    """
    stripped = "\n".join(line.split("--")[0] for line in body.splitlines())
    parts, buf, depth = [], [], 0
    for ch in stripped:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(buf).split())
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf).split())
    # Re-joining each token list collapses the newlines and alignment padding
    # from schema.sql into single spaces.
    return [" ".join(tokens) for tokens in parts if tokens]


def _apply_additive_migrations(conn: sqlite3.Connection) -> list[str]:
    """Add columns that schema.sql declares but an existing table lacks.

    `CREATE TABLE IF NOT EXISTS` silently skips tables that already exist, so a
    column added to schema.sql after first run would otherwise never appear —
    and the importer would quietly drop that column's data. This closes the gap
    for the additive case, which is the only kind of change we make in practice.
    """
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    applied: list[str] = []

    for table_match in re.finditer(
        r"CREATE TABLE IF NOT EXISTS\s+(\w+)\s*\((.*?)\n\);", schema, re.DOTALL
    ):
        table, body = table_match.group(1), table_match.group(2)
        existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        if not existing:
            continue  # table not created yet; executescript will handle it

        for decl in _split_column_defs(body):
            name = decl.split()[0]
            if name.upper() in {
                "PRIMARY", "FOREIGN", "UNIQUE", "CHECK", "CONSTRAINT",
            } or name in existing:
                continue
            # SQLite rejects ALTER TABLE ADD COLUMN for these; we do not
            # currently declare any such column, but fail loudly rather than
            # emit broken SQL if that changes.
            if "DEFAULT (" in decl.upper() or " REFERENCES " in decl.upper():
                raise RuntimeError(
                    f"cannot add {table}.{name} in place ({decl!r}); "
                    "delete the database and re-import to pick it up"
                )
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {decl}")
            applied.append(f"{table}.{name}")

    return applied


def init_schema(conn: sqlite3.Connection) -> None:
    """Apply schema.sql and seed the two book rows. Safe to re-run."""
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    _apply_additive_migrations(conn)
    for slug, meta in BOOKS.items():
        conn.execute(
            """
            INSERT INTO book (slug, title, year, gregobase_source, last_page)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (slug) DO UPDATE SET
                title = excluded.title,
                year = excluded.year,
                gregobase_source = excluded.gregobase_source,
                -- Seeded once. A value set through set_book_extent() is a
                -- measurement of the real book and must survive re-seeding.
                last_page = COALESCE(book.last_page, excluded.last_page)
            """,
            (
                slug, meta["title"], meta["year"], meta["gregobase_source"],
                meta["last_page"],
            ),
        )
    conn.commit()


@contextmanager
def session(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open an initialised connection, committing on clean exit."""
    conn = connect(db_path)
    try:
        init_schema(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Books and pages
# ---------------------------------------------------------------------------


def get_book(conn: sqlite3.Connection, slug: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM book WHERE slug = ?", (slug,)).fetchone()
    if row is None:
        raise KeyError(f"unknown book {slug!r}; expected one of {sorted(BOOKS)}")
    return row


def upsert_page(
    conn: sqlite3.Connection,
    book_slug: str,
    page_number: int,
    source_photo: str,
    processed_path: str | None = None,
    staff: dict[str, Any] | None = None,
) -> int:
    """Record a photographed page, returning its id."""
    book = get_book(conn, book_slug)
    conn.execute(
        """
        INSERT INTO page (book_id, page_number, source_photo, processed_path,
                          staff_json, processed_at)
        VALUES (?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT (book_id, page_number) DO UPDATE SET
            source_photo   = excluded.source_photo,
            processed_path = COALESCE(excluded.processed_path, page.processed_path),
            staff_json     = COALESCE(excluded.staff_json, page.staff_json),
            processed_at   = excluded.processed_at
        """,
        (
            book["id"],
            page_number,
            source_photo,
            processed_path,
            json.dumps(staff) if staff is not None else None,
        ),
    )
    row = conn.execute(
        "SELECT id FROM page WHERE book_id = ? AND page_number = ?",
        (book["id"], page_number),
    ).fetchone()
    return int(row["id"])


# ---------------------------------------------------------------------------
# GregoBase lookups
# ---------------------------------------------------------------------------


def chants_on_page(
    conn: sqlite3.Connection, book_slug: str, page_number: int
) -> list[sqlite3.Row]:
    """The chants GregoBase says should appear on this printed page.

    Used two ways: as a hint to the vision model, and as the expected count
    that segmentation accuracy is measured against.
    """
    book = get_book(conn, book_slug)
    if book["gregobase_source"] is None:
        return []
    return conn.execute(
        """
        SELECT c.id, c.incipit, c.office_part, c.mode, c.gabc, c.copyrighted,
               i.sequence, i.page_raw
        FROM gregobase_page_index i
        JOIN gregobase_chants c ON c.id = i.chant_id
        WHERE i.source = ? AND i.page_number = ?
        ORDER BY COALESCE(i.sequence, 0), c.id
        """,
        (book["gregobase_source"], page_number),
    ).fetchall()


def normalize_incipit(text: str) -> str:
    """Fold an incipit to a comparable form.

    Chant incipits vary in accentuation, punctuation and case between the
    printed page and the corpus ("Ecce nomen Dómini" vs "Ecce nomen Domini"),
    so both sides go through this before fuzzy matching.
    """
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = stripped.replace("æ", "ae").replace("Æ", "AE")
    stripped = stripped.replace("œ", "oe").replace("Œ", "OE")
    return re.sub(r"[^a-z0-9 ]+", " ", stripped.lower()).strip()


def _norm_sql(text: str | None) -> str:
    return normalize_incipit(text or "")


def register_normalizer(conn: sqlite3.Connection) -> None:
    """Expose normalize_incipit() to SQL as norm_incipit()."""
    conn.create_function("norm_incipit", 1, _norm_sql)


# ---------------------------------------------------------------------------
# The progress index
# ---------------------------------------------------------------------------
#
# Two tables answer two different questions. `book_page` answers "where did I
# leave off" — it holds every printed page whether or not it has been
# photographed, so walking it front to back is the work. `chant_todo` answers
# "what is on this page and does GregoBase already have it".
#
# Both are seeded, never authored: seed_book_pages() and sync_chant_todo() are
# safe to re-run at any time and will not overwrite a status you set by hand.


def set_book_extent(conn: sqlite3.Connection, slug: str, last_page: int) -> dict:
    """Set a book's page count and reshape its page checklist to match.

    Growing is free. Shrinking only removes pages that are still untouched —
    a page you marked stays, because a page count is an estimate and your
    having worked a page is evidence.
    """
    if last_page < 1:
        raise ValueError(f"last_page must be positive, got {last_page}")
    book = get_book(conn, slug)
    conn.execute("UPDATE book SET last_page = ? WHERE id = ?", (last_page, book["id"]))

    kept = conn.execute(
        """
        SELECT COUNT(*) AS n FROM book_page
        WHERE book_id = ? AND page_number > ? AND status != 'todo'
        """,
        (book["id"], last_page),
    ).fetchone()["n"]
    conn.execute(
        """
        DELETE FROM book_page
        WHERE book_id = ? AND page_number > ? AND status = 'todo'
        """,
        (book["id"], last_page),
    )
    result = seed_book_pages(conn, slug)
    result["kept_beyond_extent"] = kept
    return result


def seed_book_pages(conn: sqlite3.Connection, slug: str) -> dict:
    """Ensure a book_page row exists for every printed page, 1..last_page."""
    book = get_book(conn, slug)
    last_page = book["last_page"]
    if not last_page:
        raise ValueError(
            f"{slug} has no last_page; set one with set_book_extent() first"
        )
    before = conn.execute(
        "SELECT COUNT(*) AS n FROM book_page WHERE book_id = ?", (book["id"],)
    ).fetchone()["n"]
    conn.executemany(
        "INSERT OR IGNORE INTO book_page (book_id, page_number) VALUES (?, ?)",
        [(book["id"], n) for n in range(1, last_page + 1)],
    )
    after = conn.execute(
        "SELECT COUNT(*) AS n FROM book_page WHERE book_id = ?", (book["id"],)
    ).fetchone()["n"]
    return {"book": slug, "last_page": last_page, "added": after - before,
            "total": after}


def sync_chant_todo(conn: sqlite3.Connection, slug: str) -> dict:
    """Seed chant_todo from what GregoBase says this book contains.

    Matching is on (page, gregobase_chant_id) rather than on sequence, so
    re-running after a refresh adds the new entries without renumbering or
    duplicating the ones already there. Existing rows have their incipit and
    office-part refreshed — those come from the corpus and are not ours to
    disagree with — but never their state.

    The page has to be part of the key: 16 chants across the two volumes are
    printed on more than one page, and each of those printings is a separate
    thing to find when walking the book.
    """
    book = get_book(conn, slug)
    if book["gregobase_source"] is None:
        return {"book": slug, "added": 0, "updated": 0, "total": 0}

    existing_ids = {
        (r["page_number"], r["gregobase_chant_id"])
        for r in conn.execute(
            """
            SELECT page_number, gregobase_chant_id FROM chant_todo
            WHERE book_id = ? AND gregobase_chant_id IS NOT NULL
            """,
            (book["id"],),
        )
    }
    next_sequence = {
        r["page_number"]: r["n"]
        for r in conn.execute(
            """
            SELECT page_number, MAX(sequence) AS n FROM chant_todo
            WHERE book_id = ? GROUP BY page_number
            """,
            (book["id"],),
        )
    }

    # LEFT JOIN, not JOIN: a chant uploaded to GregoBase after our corpus dump
    # has a page-index row but no chant row yet, and dropping it would hide a
    # page's contents rather than show them as unknown. refresh_gregobase_index
    # backfills the incipit for these.
    rows = conn.execute(
        """
        SELECT i.page_number, i.sequence, i.chant_id AS id,
               c.incipit, c.office_part
        FROM gregobase_page_index i
        LEFT JOIN gregobase_chants c ON c.id = i.chant_id
        WHERE i.source = ?
        ORDER BY i.page_number, COALESCE(i.sequence, 0), i.chant_id
        """,
        (book["gregobase_source"],),
    ).fetchall()

    added = updated = 0
    for row in rows:
        key = (row["page_number"], row["id"])
        if key in existing_ids:
            conn.execute(
                """
                UPDATE chant_todo SET incipit = ?, office_part = ?
                WHERE book_id = ? AND page_number = ? AND gregobase_chant_id = ?
                """,
                (
                    row["incipit"], row["office_part"], book["id"],
                    row["page_number"], row["id"],
                ),
            )
            updated += 1
            continue
        sequence = next_sequence.get(row["page_number"], 0) + 1
        next_sequence[row["page_number"]] = sequence
        conn.execute(
            """
            INSERT INTO chant_todo (book_id, page_number, sequence, incipit,
                                    office_part, gregobase_chant_id, state,
                                    updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'on-gregobase', datetime('now'))
            """,
            (
                book["id"], row["page_number"], sequence, row["incipit"],
                row["office_part"], row["id"],
            ),
        )
        existing_ids.add(key)
        added += 1

    total = conn.execute(
        "SELECT COUNT(*) AS n FROM chant_todo WHERE book_id = ?", (book["id"],)
    ).fetchone()["n"]
    return {"book": slug, "added": added, "updated": updated, "total": total}


def add_chant_todo(
    conn: sqlite3.Connection,
    slug: str,
    page_number: int,
    incipit: str | None = None,
    office_part: str | None = None,
    state: str = "todo",
    notes: str | None = None,
) -> int:
    """Record a chant found on a page that GregoBase does not list — a hole."""
    if state not in CHANT_STATES:
        raise ValueError(f"unknown state {state!r}; expected one of {CHANT_STATES}")
    book = get_book(conn, slug)
    highest = conn.execute(
        "SELECT MAX(sequence) AS n FROM chant_todo WHERE book_id = ? AND page_number = ?",
        (book["id"], page_number),
    ).fetchone()["n"]
    sequence = (highest or 0) + 1
    conn.execute(
        """
        INSERT INTO chant_todo (book_id, page_number, sequence, incipit,
                                office_part, state, notes, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
        """,
        (book["id"], page_number, sequence, incipit, office_part, state, notes),
    )
    return int(conn.execute("SELECT last_insert_rowid() AS id").fetchone()["id"])


def set_page_status(
    conn: sqlite3.Connection,
    slug: str,
    page_number: int,
    status: str,
    note: str | None = None,
) -> None:
    if status not in PAGE_STATUSES:
        raise ValueError(f"unknown status {status!r}; expected one of {PAGE_STATUSES}")
    book = get_book(conn, slug)
    conn.execute(
        """
        INSERT INTO book_page (book_id, page_number, status, note, updated_at)
        VALUES (?, ?, ?, ?, datetime('now'))
        ON CONFLICT (book_id, page_number) DO UPDATE SET
            status     = excluded.status,
            note       = COALESCE(excluded.note, book_page.note),
            updated_at = excluded.updated_at
        """,
        (book["id"], page_number, status, note),
    )


def set_chant_state(
    conn: sqlite3.Connection, todo_id: int, state: str, notes: str | None = None
) -> None:
    if state not in CHANT_STATES:
        raise ValueError(f"unknown state {state!r}; expected one of {CHANT_STATES}")
    conn.execute(
        """
        UPDATE chant_todo
        SET state = ?, notes = COALESCE(?, notes), updated_at = datetime('now')
        WHERE id = ?
        """,
        (state, notes, todo_id),
    )


def todo_for_page(
    conn: sqlite3.Connection, slug: str, page_number: int
) -> list[sqlite3.Row]:
    """Every chant slot on a printed page, GregoBase-derived and hand-added."""
    book = get_book(conn, slug)
    return conn.execute(
        """
        SELECT * FROM chant_todo
        WHERE book_id = ? AND page_number = ?
        ORDER BY sequence
        """,
        (book["id"], page_number),
    ).fetchall()


def next_todo_page(
    conn: sqlite3.Connection, slug: str, holes_only: bool = False
) -> int | None:
    """The lowest page not yet dealt with — i.e. where you left off.

    Derived rather than stored, so it cannot drift out of step with the work
    the way a saved bookmark would. `holes_only` skips ahead to pages where
    GregoBase has nothing, which is where the transcription work actually is.
    """
    book = get_book(conn, slug)
    sql = """
        SELECT p.page_number FROM book_page p
        WHERE p.book_id = ? AND p.status IN ('todo', 'scanned')
    """
    if holes_only:
        sql += """
          AND NOT EXISTS (
              SELECT 1 FROM chant_todo t
              WHERE t.book_id = p.book_id AND t.page_number = p.page_number
                AND t.gregobase_chant_id IS NOT NULL
          )
        """
    sql += " ORDER BY p.page_number LIMIT 1"
    row = conn.execute(sql, (book["id"],)).fetchone()
    return int(row["page_number"]) if row else None


def coverage(conn: sqlite3.Connection, slug: str) -> dict:
    """Everything the status report needs, in one pass per book."""
    book = get_book(conn, slug)
    pages = {
        r["status"]: r["n"]
        for r in conn.execute(
            "SELECT status, COUNT(*) AS n FROM book_page WHERE book_id = ? "
            "GROUP BY status",
            (book["id"],),
        )
    }
    states = {
        r["state"]: r["n"]
        for r in conn.execute(
            "SELECT state, COUNT(*) AS n FROM chant_todo WHERE book_id = ? "
            "GROUP BY state",
            (book["id"],),
        )
    }
    indexed_pages = conn.execute(
        "SELECT COUNT(DISTINCT page_number) AS n FROM chant_todo WHERE book_id = ?",
        (book["id"],),
    ).fetchone()["n"]
    photographed = conn.execute(
        "SELECT COUNT(*) AS n FROM page WHERE book_id = ?", (book["id"],)
    ).fetchone()["n"]

    total_pages = sum(pages.values())
    settled = sum(pages.get(s, 0) for s in PAGE_SETTLED)
    return {
        "book": slug,
        "title": book["title"],
        "gregobase_source": book["gregobase_source"],
        "last_page": book["last_page"],
        "pages_total": total_pages,
        "pages_by_status": pages,
        "pages_settled": settled,
        "pages_percent": (100.0 * settled / total_pages) if total_pages else 0.0,
        "pages_with_gregobase": indexed_pages,
        "pages_photographed": photographed,
        "chants_total": sum(states.values()),
        "chants_by_state": states,
        "chants_on_gregobase": states.get("on-gregobase", 0),
        "next_page": next_todo_page(conn, slug),
        "next_hole_page": next_todo_page(conn, slug, holes_only=True),
    }


def progress_rows(conn: sqlite3.Connection, slug: str) -> list[dict]:
    """One entry per printed page, with its chant slots attached.

    The shape the Markdown renderer and the editor both want: pages in order,
    each carrying its status and whatever GregoBase knows about it.
    """
    book = get_book(conn, slug)
    chants: dict[int, list[sqlite3.Row]] = {}
    for row in conn.execute(
        "SELECT * FROM chant_todo WHERE book_id = ? ORDER BY page_number, sequence",
        (book["id"],),
    ):
        chants.setdefault(row["page_number"], []).append(row)

    photographed = {
        r["page_number"]: r["source_photo"]
        for r in conn.execute(
            "SELECT page_number, source_photo FROM page WHERE book_id = ?",
            (book["id"],),
        )
    }
    return [
        {
            "page_number": r["page_number"],
            "status": r["status"],
            "note": r["note"],
            "photo": photographed.get(r["page_number"]),
            "chants": chants.get(r["page_number"], []),
        }
        for r in conn.execute(
            "SELECT * FROM book_page WHERE book_id = ? ORDER BY page_number",
            (book["id"],),
        )
    ]


# ---------------------------------------------------------------------------
# Chants
# ---------------------------------------------------------------------------


def upsert_chant(conn: sqlite3.Connection, page_id: int, sequence: int, **fields: Any) -> int:
    """Create or update a chant at (page, sequence), returning its id.

    Only the fields passed are touched — this is called repeatedly as the
    pipeline learns more about a chant (segmented, then recognised, then
    matched, then reviewed) and each stage must not clobber the others.
    """
    book_id = conn.execute(
        "SELECT book_id FROM page WHERE id = ?", (page_id,)
    ).fetchone()["book_id"]

    conn.execute(
        """
        INSERT INTO chant (book_id, page_id, sequence)
        VALUES (?, ?, ?)
        ON CONFLICT (page_id, sequence) DO NOTHING
        """,
        (book_id, page_id, sequence),
    )
    chant_id = int(
        conn.execute(
            "SELECT id FROM chant WHERE page_id = ? AND sequence = ?",
            (page_id, sequence),
        ).fetchone()["id"]
    )
    if fields:
        update_chant(conn, chant_id, **fields)
    return chant_id


_CHANT_COLUMNS = {
    "incipit", "office_part", "mode", "gabc", "gabc_vision", "gabc_gregobase",
    "chosen_basis", "gregobase_chant_id", "match_score", "vision_confidence",
    "candidates_differ", "continues_from", "review_status", "needs_review",
    "review_notes", "gabc_path",
}


def update_chant(conn: sqlite3.Connection, chant_id: int, **fields: Any) -> None:
    unknown = set(fields) - _CHANT_COLUMNS
    if unknown:
        raise ValueError(f"unknown chant column(s): {sorted(unknown)}")
    if not fields:
        return
    assignments = ", ".join(f"{col} = ?" for col in fields)
    conn.execute(
        f"UPDATE chant SET {assignments}, updated_at = datetime('now') WHERE id = ?",
        (*fields.values(), chant_id),
    )


def get_chant(conn: sqlite3.Connection, chant_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM chant WHERE id = ?", (chant_id,)).fetchone()


def review_queue(conn: sqlite3.Connection, limit: int | None = None) -> list[sqlite3.Row]:
    """Chants awaiting review, least confident first.

    Ordering by confidence ascending puts the transcriptions most likely to be
    wrong in front of the user first, while flagged alignment mismatches come
    ahead of everything.
    """
    sql = """
        SELECT c.*, p.page_number, b.slug AS book_slug
        FROM chant c
        JOIN page p ON p.id = c.page_id
        JOIN book b ON b.id = c.book_id
        WHERE c.review_status = 'pending'
        ORDER BY c.needs_review DESC,
                 COALESCE(c.vision_confidence, 0) ASC,
                 b.slug, p.page_number, c.sequence
    """
    if limit is not None:
        sql += " LIMIT ?"
        return conn.execute(sql, (limit,)).fetchall()
    return conn.execute(sql).fetchall()


# ---------------------------------------------------------------------------
# Systems and syllables
# ---------------------------------------------------------------------------


def upsert_system(
    conn: sqlite3.Connection,
    chant_id: int,
    sequence: int,
    crop_path: str,
    bbox: tuple[int, int, int, int] | None = None,
    clef: str | None = None,
    gabc: str | None = None,
    confidence: float | None = None,
) -> int:
    x, y, w, h = bbox if bbox else (None, None, None, None)
    conn.execute(
        """
        INSERT INTO chant_system (chant_id, sequence, crop_path,
                                  bbox_x, bbox_y, bbox_w, bbox_h,
                                  clef, gabc, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (chant_id, sequence) DO UPDATE SET
            crop_path  = excluded.crop_path,
            bbox_x     = excluded.bbox_x,
            bbox_y     = excluded.bbox_y,
            bbox_w     = excluded.bbox_w,
            bbox_h     = excluded.bbox_h,
            clef       = COALESCE(excluded.clef, chant_system.clef),
            gabc       = COALESCE(excluded.gabc, chant_system.gabc),
            confidence = COALESCE(excluded.confidence, chant_system.confidence)
        """,
        (chant_id, sequence, crop_path, x, y, w, h, clef, gabc, confidence),
    )
    return int(
        conn.execute(
            "SELECT id FROM chant_system WHERE chant_id = ? AND sequence = ?",
            (chant_id, sequence),
        ).fetchone()["id"]
    )


def systems_for_chant(conn: sqlite3.Connection, chant_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM chant_system WHERE chant_id = ? ORDER BY sequence",
        (chant_id,),
    ).fetchall()


def replace_syllables(
    conn: sqlite3.Connection,
    chant_id: int,
    pairs: Sequence[tuple[str | None, str | None]],
    system_id: int | None = None,
) -> None:
    """Replace a chant's syllable/neume pairs wholesale."""
    conn.execute("DELETE FROM syllable WHERE chant_id = ?", (chant_id,))
    conn.executemany(
        """
        INSERT INTO syllable (chant_id, system_id, sequence, text, neume)
        VALUES (?, ?, ?, ?, ?)
        """,
        [
            (chant_id, system_id, i, text, neume)
            for i, (text, neume) in enumerate(pairs)
        ],
    )


def syllables_for_chant(conn: sqlite3.Connection, chant_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM syllable WHERE chant_id = ? ORDER BY sequence",
        (chant_id,),
    ).fetchall()


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def record_provenance(
    conn: sqlite3.Connection,
    chant_id: int,
    event: str,
    basis: str | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    """Append an audit entry. Never updates or deletes — this is the trail."""
    conn.execute(
        "INSERT INTO provenance (chant_id, event, basis, detail) VALUES (?, ?, ?, ?)",
        (chant_id, event, basis, json.dumps(detail) if detail else None),
    )


def provenance_for_chant(conn: sqlite3.Connection, chant_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM provenance WHERE chant_id = ? ORDER BY created_at, id",
        (chant_id,),
    ).fetchall()


# ---------------------------------------------------------------------------
# .gabc files on disk
# ---------------------------------------------------------------------------


def slugify(text: str, fallback: str = "chant") -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", normalize_incipit(text)).strip("-")
    return slug[:60] or fallback


def write_gabc_file(
    conn: sqlite3.Connection,
    chant_id: int,
    gabc: str,
    chants_dir: Path = CHANTS_DIR,
) -> Path:
    """Write a chant's GABC to disk and record the path on its row.

    The file is the editable artefact; the database row is the index. Both are
    written together so they cannot drift.
    """
    row = conn.execute(
        """
        SELECT c.id, c.incipit, c.sequence, p.page_number, b.slug AS book_slug
        FROM chant c
        JOIN page p ON p.id = c.page_id
        JOIN book b ON b.id = c.book_id
        WHERE c.id = ?
        """,
        (chant_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"no chant with id {chant_id}")

    name = f"{row['sequence']:02d}-{slugify(row['incipit'] or '')}.gabc"
    path = Path(chants_dir) / row["book_slug"] / f"{row['page_number']:04d}" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(gabc, encoding="utf-8")

    rel = path.relative_to(PROJECT_ROOT).as_posix()
    update_chant(conn, chant_id, gabc_path=rel)
    return path


def read_gabc_file(path: Path | str) -> str:
    return Path(path).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Bulk helpers used by the corpus importer
# ---------------------------------------------------------------------------


def bulk_insert(
    conn: sqlite3.Connection,
    table: str,
    columns: Sequence[str],
    rows: Iterable[Sequence[Any]],
) -> int:
    placeholders = ", ".join("?" for _ in columns)
    collist = ", ".join(columns)
    cur = conn.executemany(
        f"INSERT OR REPLACE INTO {table} ({collist}) VALUES ({placeholders})", rows
    )
    return cur.rowcount


if __name__ == "__main__":
    with session() as conn:
        init_schema(conn)
        tables = [
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        print(f"database: {DB_PATH}")
        print(f"tables:   {', '.join(tables)}")
        for row in conn.execute("SELECT slug, title, gregobase_source FROM book"):
            print(f"  book {row['slug']}: {row['title']} (source {row['gregobase_source']})")

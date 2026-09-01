"""Local server for the chant review client.

Serves the static viewer and a small JSON API over Python's stdlib HTTP
server — no framework, nothing to install. The browser cannot touch the
filesystem or run the pipeline, so everything of substance happens here:

    GET  /api/config              current source/export folders
    POST /api/config              set them (paths are validated)
    GET  /api/files               raw files in the source folder + index status
    POST /api/pdf/render          render a PDF's pages to PNGs (once, cached)
    GET  /api/image               serve a raw page image
    GET  /api/overlay             detection overlay for an image (cached PNG)
    POST /api/detect              run staff/note detection, return positions
                                  and a draft GABC skeleton
    GET  /api/partials            exported files still open for continuation
    POST /api/export              write a .gabc (new, append, or prepend) and
                                  update index.md
    POST /api/status              set a raw file's status (e.g. mark done)

State lives in two human-readable files, both in the folders the user picked:
`index.md` in the source folder (the tracking table) and the exported .gabc
files themselves. The server keeps nothing else.

Usage:
    python editor/server.py            # http://localhost:8531
    python editor/server.py --port N
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
import re
import sys
import threading
import urllib.parse
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

EDITOR_DIR = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / "work" / "viewer_cache"
CONFIG_PATH = PROJECT_ROOT / "work" / "viewer_config.json"

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}

# Folders holding pre-correction copies of pages, hidden from the file list.
BACKUP_SUFFIX = "_raw"

INDEX_HEADER = "|Raw File Name|Source|Status|Export File Name|"
INDEX_DIVIDER = "|---|---|---|---|"

# Status vocabulary. `partial` = exported but the chant continues on another
# page; `done` = the user has declared the raw file finished.
#
# The two `skip-*` statuses are the pages that need no transcription at all, and
# they are the commonest outcome of walking a book. Keeping them apart from
# `done` records *why* a page was passed over: `skip-grego` means GregoBase
# already holds what is printed there, `skip-nochant` means nothing is printed
# there to hold.
STATUSES = {"pending", "exported", "partial", "done", "skip-grego", "skip-nochant"}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class Config:
    source_dir: str = ""
    export_dir: str = ""

    @classmethod
    def load(cls) -> "Config":
        if CONFIG_PATH.exists():
            try:
                data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                return cls(
                    source_dir=data.get("source_dir", ""),
                    export_dir=data.get("export_dir", ""),
                )
            except (json.JSONDecodeError, OSError):
                pass
        return cls()

    def save(self) -> None:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(
            json.dumps({"source_dir": self.source_dir, "export_dir": self.export_dir},
                       indent=2),
            encoding="utf-8",
        )


CONFIG = Config.load()
_LOCK = threading.Lock()   # index.md and export writes are read-modify-write


# ---------------------------------------------------------------------------
# The index file
# ---------------------------------------------------------------------------


def index_path(source_dir: Path) -> Path:
    return source_dir / "index.md"


def read_index(source_dir: Path) -> dict[str, dict]:
    """Parse index.md into {raw_file_name: row}. Tolerant of hand edits."""
    path = index_path(source_dir)
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("|") or line.startswith("|--"):
            continue
        # Strip exactly one pipe from each end, not every trailing one:
        # `str.strip("|")` eats both bars of a row whose last cell is empty,
        # leaving three cells and silently dropping the row. Every skipped
        # page has an empty Export column, so that lost the status of exactly
        # the rows this table exists to remember.
        inner = line[1:-1] if line.endswith("|") else line[1:]
        cells = [c.strip() for c in inner.split("|")]
        if len(cells) < 4 or cells[0] == "Raw File Name":
            continue
        rows[cells[0]] = {
            "raw": cells[0],
            "source": cells[1],
            "status": cells[2] if cells[2] in STATUSES else "pending",
            "export": cells[3],
        }
    return rows


def write_index(source_dir: Path, rows: dict[str, dict]) -> None:
    lines = [INDEX_HEADER, INDEX_DIVIDER]
    for name in sorted(rows):
        row = rows[name]
        lines.append(
            f"|{row['raw']}|{row.get('source', '')}|{row.get('status', 'pending')}"
            f"|{row.get('export', '')}|"
        )
    index_path(source_dir).write_text("\n".join(lines) + "\n", encoding="utf-8")


def update_index(source_dir: Path, raw_name: str, **fields) -> dict:
    with _LOCK:
        rows = read_index(source_dir)
        row = rows.get(raw_name) or {
            "raw": raw_name, "source": "", "status": "pending", "export": "",
        }
        row.update({k: v for k, v in fields.items() if v is not None})
        rows[raw_name] = row
        write_index(source_dir, rows)
        return row


# ---------------------------------------------------------------------------
# The progress index
# ---------------------------------------------------------------------------
#
# index.md tracks one folder of photographs; the database tracks both books.
# They answer different questions and neither replaces the other, so the editor
# writes to both — but the database is optional here. A missing or unreadable
# database must never stop the viewer from opening a page, so every call into
# it is guarded and falls back to "we do not know".

# How an index.md status translates to a book_page status. `pending` is absent
# deliberately: it means nothing has happened yet, which is what the database
# already says.
#
# `skip-grego` settles a page as `done` because that is what it is — the page is
# finished, it just took no work. The finer distinction between "GregoBase had
# it" and "we uploaded it" already lives per chant in chant_todo.state, which is
# where it belongs.
DB_STATUS = {
    "done": "done",
    "exported": "scanned",
    "partial": "scanned",
    "skip-grego": "done",
    "skip-nochant": "no-chants",
}

# Statuses that settle a page outright, rather than merely advancing it.
DB_DECISIVE = {"done", "no-chants", "skipped"}


def _db():
    """The db package, or None if it cannot be loaded. Imported lazily."""
    try:
        from db import pagemap, store   # noqa: PLC0415 — keeps startup instant
        return store, pagemap
    except Exception:
        return None


def printed_pages(folder: Path) -> dict[str, int]:
    """{filename: printed page} for one folder, from its pages.json."""
    loaded = _db()
    if loaded is None:
        return {}
    _, pagemap = loaded
    try:
        return dict(pagemap.resolve_folder(folder))
    except Exception:
        # No sidecar, or one that does not describe this folder. Guessing a
        # page number would be worse than showing none.
        return {}


def page_book(folder: Path) -> str | None:
    loaded = _db()
    if loaded is None:
        return None
    _, pagemap = loaded
    try:
        page_map = pagemap.load(folder)
    except Exception:
        return None
    return page_map.book if page_map else None


def gregobase_for_pages(book: str, pages: list[int]) -> dict[int, list[dict]]:
    """What GregoBase lists for each of these printed pages."""
    loaded = _db()
    if loaded is None or not pages:
        return {}
    store, _ = loaded
    found: dict[int, list[dict]] = {}
    try:
        with store.session() as conn:
            for page in sorted(set(pages)):
                found[page] = [
                    {
                        "chant_id": row["id"],
                        "incipit": row["incipit"],
                        "office_part": row["office_part"],
                        "mode": row["mode"],
                        "has_gabc": bool(row["gabc"]),
                    }
                    for row in store.chants_on_page(conn, book, page)
                ]
    except Exception:
        return {}
    return found


def record_page_status(folder: Path, filename: str, status: str) -> None:
    """Mirror an index.md status onto book_page, without ever regressing it."""
    mapped = DB_STATUS.get(status)
    loaded = _db()
    if mapped is None or loaded is None:
        return
    store, _ = loaded
    book = page_book(folder)
    page = printed_pages(folder).get(filename)
    if book is None or page is None:
        return
    try:
        with store.session() as conn:
            current = conn.execute(
                "SELECT status FROM book_page WHERE book_id = "
                "(SELECT id FROM book WHERE slug = ?) AND page_number = ?",
                (book, page),
            ).fetchone()
            # A decision outranks everything; 'scanned' only advances a page
            # nobody has decided about yet.
            if (
                mapped in DB_DECISIVE
                or current is None
                or current["status"] == "todo"
            ):
                store.set_page_status(conn, book, page, mapped)
    except Exception:
        return


# ---------------------------------------------------------------------------
# Detection (lazy imports keep server start instant)
# ---------------------------------------------------------------------------


def text_exclusion_boxes(words, staves) -> list[tuple[float, float, float, float]]:
    """OCR word boxes that sit in a staff's *notation* band but are text.

    The psalm reference ('Ps 141,6') is printed just above the first staff,
    inside the band the note detector scans, and its digits make convincing
    note heads. Lyric-line words sit *below* their staff and are not offered
    for exclusion — only words overlapping the strip above a staff's top
    line qualify.
    """
    boxes = []
    for word in words:
        centre_y = word.y + word.h / 2
        for staff in staves:
            spacing = staff.spacing
            if staff.line_y[0] - 1.6 * spacing <= centre_y <= staff.line_y[0] - 0.3 * spacing:
                boxes.append((word.x, word.y, word.w, word.h))
                break
    return boxes


# One page's reading, kept so it is not computed twice for the same file.
#
# Opening a page used to run the whole pipeline TWICE: /api/detect built the
# structured reading, and the overlay PNG built its own copy to draw. Both
# call read_words and read_page, and read_words is the expensive one - it
# OCRs the page and then each lyric band separately, so a page with five
# staves is six OCR passes, and doing it twice made twelve. That is the lag
# when moving between pages.
#
# Keyed on the file's modification time, so editing or replacing an image
# invalidates it by itself. Small on purpose: these hold decoded images and
# a page's worth of notes, and only the last few pages are ever wanted.
_READING_CACHE: "OrderedDict[tuple[str, int], dict]" = OrderedDict()
_READING_CACHE_MAX = 4

# One reader at a time. The viewer asks for /api/detect and the overlay at
# the same moment, and without this both find the cache empty and both read
# the page - which is the doubled work the cache exists to remove, just
# moved rather than fixed. Holding the lock across the read makes the second
# request wait for the first and then take its result.
#
# A single lock, not one per page: this server has one user, and two
# different pages being opened at once is not a case worth the complexity.
_READING_LOCK = threading.Lock()


def page_reading(image_path: Path) -> dict:
    """Everything the pipeline knows about one page, computed once.

    Returns the greyscale image, the binarised copy, the staves, the OCR
    words, the per-staff readings, and any warnings - which is exactly the
    set both /api/detect and the overlay renderer need.
    """
    key = (str(image_path), image_path.stat().st_mtime_ns)
    hit = _READING_CACHE.get(key)
    if hit is not None:
        _READING_CACHE.move_to_end(key)
        return hit

    with _READING_LOCK:
        # Look again: another request may have read this page while this one
        # was waiting for the lock, which is the common case here.
        hit = _READING_CACHE.get(key)
        if hit is not None:
            _READING_CACHE.move_to_end(key)
            return hit
        return _read_page_uncached(image_path, key)


def _read_page_uncached(image_path: Path, key) -> dict:
    """The actual work, called with _READING_LOCK held."""
    import cv2

    from pipeline import lyrics as lyrics_mod
    from pipeline import preprocess, staffread

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"unreadable image: {image_path}")

    binary = preprocess.sauvola_threshold(gray)
    staves, warnings = preprocess.detect_staves(binary)

    # Lyrics are optional: Windows OCR may lack a language pack, and a
    # notation-only draft is still worth having.
    words = []
    if lyrics_mod.available():
        try:
            words = lyrics_mod.read_words(image_path)
        except Exception as exc:                              # noqa: BLE001
            warnings = list(warnings) + [f"lyric OCR failed: {exc}"]
    else:
        warnings = list(warnings) + [
            "lyric OCR unavailable (no Windows OCR language pack)"
        ]

    readings, read_warnings = staffread.read_page(
        image_path, exclude_boxes=text_exclusion_boxes(words, staves)
    )

    entry = {
        "gray": gray,
        "binary": binary,
        "staves": staves,
        "words": words,
        "readings": readings,
        "warnings": list(warnings) + list(read_warnings),
    }
    _READING_CACHE[key] = entry
    while len(_READING_CACHE) > _READING_CACHE_MAX:
        _READING_CACHE.popitem(last=False)
    return entry


def forget_page(image_path: Path) -> None:
    """Drop a page from the cache, so the next read redoes the work."""
    for key in [k for k in _READING_CACHE if k[0] == str(image_path)]:
        del _READING_CACHE[key]


def chant_drafts(readings, words, staves, binary, image_path) -> list[dict]:
    """One entry per chant on the page, each with its own GABC.

    A page of an antiphonale often carries more than one chant, and the
    whole-page draft runs them together - two chants concatenated is not a
    chant, and cannot be exported as one. staffread.chant_blocks says where
    the breaks are; this renders each block on its own.

    The staves and readings are RE-INDEXED for each block, because
    gabc_with_lyrics locates a staff by its reading's position in the list
    it is handed. Passing a subset of readings alongside the full staff list
    would silently pair the second chant's music with the first chant's
    lyrics.
    """
    import dataclasses

    from pipeline import lyrics as lyrics_mod
    from pipeline import staffread

    blocks = staffread.chant_blocks(staves)
    by_staff = {r.index: r for r in readings}

    drafts: list[dict] = []
    for number, block in enumerate(blocks, start=1):
        sub_staves = [staves[i] for i in block]
        sub_readings = []
        for position, staff_index in enumerate(block):
            reading = by_staff.get(staff_index)
            if reading is not None:
                sub_readings.append(dataclasses.replace(reading,
                                                        index=position))
        if not sub_readings:
            continue
        if words:
            top = sub_staves[0].line_y[0] - 3.0 * sub_staves[0].spacing
            bottom = sub_staves[-1].line_y[-1] + 4.0 * sub_staves[-1].spacing
            block_words = [w for w in words if top <= w.y + w.h / 2 <= bottom]
            draft = lyrics_mod.gabc_with_lyrics(
                sub_readings, block_words, sub_staves,
                binary=binary, image_path=image_path)
        else:
            draft = staffread.to_gabc_draft(sub_readings)
        drafts.append({
            "index": number,
            "staves": block,
            "top": float(sub_staves[0].line_y[0]
                         - 2.0 * sub_staves[0].spacing),
            "bottom": float(sub_staves[-1].line_y[-1]
                            + 3.0 * sub_staves[-1].spacing),
            "gabc": draft,
        })
    return drafts


def run_detection(image_path: Path) -> dict:
    """The full structured reading: clef, shaped notes, bars, and lyrics."""
    from pipeline import lyrics as lyrics_mod
    from pipeline import staffread

    page = page_reading(image_path)
    binary = page["binary"]
    staves = page["staves"]
    words = page["words"]
    readings = page["readings"]
    warnings = list(page["warnings"])

    if words:
        draft = lyrics_mod.gabc_with_lyrics(
            readings, words, staves, binary=binary, image_path=image_path
        )
    else:
        draft = staffread.to_gabc_draft(readings)

    all_notes = [n for r in readings for n in r.notes]
    all_bars = [(r.index, b) for r in readings for b in r.bars]

    # Which NEUME each note belongs to. A head's own shape does not say what
    # figure it is part of, and for the porrectus that is the whole point:
    # its first two notes are drawn as one diagonal ribbon rather than as
    # heads, so the viewer needs the figure to explain what it is showing.
    from pipeline import accidentals as accidentals_mod
    from pipeline import figures as figures_mod
    from pipeline import noteshapes as noteshapes_mod

    # The ribbon trace needs ink with the staff lines gone, or every line
    # crossing the swoosh reads as part of it.
    ink = noteshapes_mod.strip_lines(binary) > 0
    note_figure: dict[int, dict] = {}
    all_figures: list[dict] = []
    for reading in readings:
        spacing = float(staves[reading.index].spacing) if reading.index < len(staves) else 30.0
        for figure in figures_mod.read_figures(reading.notes, spacing, ink):
            entry = {
                "staff": reading.index,
                "name": figure.name,
                "contour": figure.contour,
                "size": figure.size,
                "swoosh_confirmed": figure.swoosh_confirmed,
                "positions": "".join(n.position for n in figure.notes),
                "index": len(all_figures),
            }
            all_figures.append(entry)
            for role, note in enumerate(figure.notes):
                note_figure[id(note)] = {"figure": entry["index"], "role": role}

    return {
        "staves": [
            {
                "index": s.index,
                "line_y": s.line_y,
                "spacing": s.spacing,
                "confidence": s.confidence,
            }
            for s in staves
        ],
        "clefs": [
            {"staff": r.index, "clef": r.clef, "confidence": r.clef_confidence}
            for r in readings
        ],
        "notes": [
            {
                "staff": r.index, "x": n.x, "y": n.y, "position": n.position,
                "shape": n.shape, "column": n.column, "score": n.score,
                # What the viewer shows when a note is clicked: the printed
                # name of the kind, the GABC it will write, and how sure the
                # classifier was — an uncertain reading should look uncertain.
                "kind": n.kind,
                "stem": n.stem,
                "gabc": n.gabc_letter(),
                "kind_score": round(n.kind_score, 3),
                "kind_margin": round(n.kind_margin, 3),
                "spacing": staves[r.index].spacing if r.index < len(staves) else 0,
                **note_figure.get(id(n), {"figure": None, "role": 0}),
            }
            for r in readings for n in r.notes
        ],
        "figures": all_figures,
        # Accidentals, with the ones the engine actually applied marked as
        # such. A suggestion is shown so the reader can judge it; it is
        # never written into the GABC.
        "accidentals": [
            {
                "staff": r.index, "kind": a.kind, "x": a.x, "y": a.y,
                "position": a.position, "gabc": a.gabc,
                "score": round(a.score, 3),
                "applied": accidentals_mod.is_auto(a),
                "spacing": staves[r.index].spacing if r.index < len(staves) else 0,
            }
            for r in readings for a in r.accidentals
        ],
        "bars": [
            {"staff": staff_index, "x": b.x, "kind": b.kind}
            for staff_index, b in all_bars
        ],
        "lyric_words": [
            {"text": w.text, "x": w.x, "y": w.y, "w": w.w, "h": w.h}
            for w in words
        ],
        "pitch_string": " ".join(n.position for n in all_notes),
        "gabc_skeleton": draft,
        "chants": chant_drafts(readings, words, staves, binary, image_path),
        "warnings": warnings,
    }


def make_overlay(image_path: Path, cache_key: str) -> Path:
    """Render the reading engine's full view onto the page; cache by mtime.

    Everything the engine believes is drawn where it believes it: staff
    lines, the clef with its label, note circles (squares red, diamonds
    blue), bar lines with their GABC kind, and boxes around OCR'd lyric
    words — so a recognition error is visible at the exact spot it happened.
    """
    # Only the drawing library is needed here now; the reading itself comes
    # from page_reading, which the detect endpoint has usually already paid
    # for.
    import cv2

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"{cache_key}.png"
    if out.exists() and out.stat().st_mtime >= image_path.stat().st_mtime:
        return out

    # The same reading /api/detect uses; computing it again here is what
    # made opening a page cost two full passes over the image.
    page = page_reading(image_path)
    gray = page["gray"]
    binary = page["binary"]
    staves = page["staves"]
    overlay_words = page["words"]
    readings = page["readings"]

    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    for staff in staves:
        for y in staff.line_y:
            cv2.line(canvas, (0, int(y)), (canvas.shape[1], int(y)),
                     (120, 210, 120), 1, cv2.LINE_AA)

    for reading in readings:
        staff = staves[reading.index]
        spacing = staff.spacing

        # Clef label at the staff head.
        if reading.clef:
            cv2.putText(
                canvas, reading.clef,
                (8, int(staff.line_y[0]) - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 120, 30), 2, cv2.LINE_AA,
            )

        # Notes: squares red, diamonds blue, stacked columns joined.
        for note in reading.notes:
            colour = (230, 90, 0) if note.shape == "inclinatum" else (0, 0, 230)
            cv2.circle(canvas, (int(note.x), int(note.y)), 7, colour, 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                note.position.upper() if note.shape == "inclinatum" else note.position,
                (int(note.x) - 5, int(note.y) - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 60, 0), 1, cv2.LINE_AA,
            )
        # Join stacked columns with a light tie so podatus groups are visible.
        by_column: dict[int, list] = {}
        for note in reading.notes:
            by_column.setdefault(note.column, []).append(note)
        for column_notes in by_column.values():
            if len(column_notes) > 1:
                ys = [int(n.y) for n in column_notes]
                x = int(column_notes[0].x)
                cv2.line(canvas, (x, min(ys)), (x, max(ys)),
                         (180, 120, 255), 2, cv2.LINE_AA)

        # Bars, labelled with their kind.
        for bar in reading.bars:
            y0 = int(staff.line_y[0] - 0.8 * spacing)
            y1 = int(staff.line_y[3] + 0.5 * spacing)
            cv2.line(canvas, (int(bar.x), y0), (int(bar.x), y1),
                     (0, 165, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, bar.kind, (int(bar.x) - 6, y1 + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 130, 220), 2, cv2.LINE_AA)

    # Lyric words (already OCR'd above for the exclusion boxes).
    for word in overlay_words:
        p0 = (int(word.x), int(word.y))
        p1 = (int(word.x + word.w), int(word.y + word.h))
        cv2.rectangle(canvas, p0, p1, (190, 190, 90), 1)

    cv2.imwrite(str(out), canvas)
    return out


def render_pdf(pdf_path: Path, dpi: int = 200) -> list[str]:
    """Render a PDF's pages next to it, once; return the page file names."""
    import pypdfium2 as pdfium
    from PIL import Image

    out_dir = pdf_path.parent / f"{pdf_path.stem}_pages"
    out_dir.mkdir(exist_ok=True)

    existing = sorted(out_dir.glob("page_*.png"))
    document = pdfium.PdfDocument(str(pdf_path))
    if len(existing) == len(document):
        return [f"{out_dir.name}/{p.name}" for p in existing]

    scale = dpi / 72.0
    names: list[str] = []
    for index in range(len(document)):
        page_path = out_dir / f"page_{index + 1:03d}.png"
        if not page_path.exists():
            image = document[index].render(scale=scale).to_pil().convert("L")
            # Straighten as it is written. These PDFs are photographs of an
            # open book, and their staff lines slope by one to two staff
            # positions across the width - which every later stage reads as
            # pitch error, because it locates a note by comparing its row
            # against four scalar line positions. See
            # preprocess.straighten_page; a page already level is returned
            # untouched, so this costs nothing on a flat scan.
            from pipeline import preprocess as _pre

            import numpy as _np

            fixed, _info = _pre.straighten_page(_np.array(image))
            Image.fromarray(fixed).save(page_path)
        names.append(f"{out_dir.name}/{page_path.name}")
    return names


# ---------------------------------------------------------------------------
# Path safety
# ---------------------------------------------------------------------------


def resolve_in(base: Path, relative: str) -> Path:
    """Resolve a client-supplied relative path, refusing escapes."""
    candidate = (base / relative).resolve()
    if not candidate.is_relative_to(base.resolve()):
        raise PermissionError(f"path escapes the working folder: {relative}")
    return candidate


def safe_export_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._ \-]", "", name).strip()
    if not cleaned:
        raise ValueError("empty export file name")
    if not cleaned.lower().endswith(".gabc"):
        cleaned += ".gabc"
    return cleaned


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # -- helpers ----------------------------------------------------------

    def _json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message: str, status: int = 400) -> None:
        self._json({"error": message}, status)

    def _file(self, path: Path, content_type: str) -> None:
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _query(self) -> dict[str, str]:
        parsed = urllib.parse.urlparse(self.path)
        return {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}

    def log_message(self, format, *args):  # quieter console
        # args can contain non-strings (send_error passes an HTTPStatus), so
        # coerce before inspecting — a logging helper must never take the
        # request handler down with it.
        first = str(args[0]) if args else ""
        if "/api/" in first:
            return
        super().log_message(format, *args)

    # -- routing ----------------------------------------------------------

    def do_GET(self):
        route = urllib.parse.urlparse(self.path).path
        try:
            if route == "/" or route == "/index.html":
                self._file(EDITOR_DIR / "index.html", "text/html; charset=utf-8")
            elif route == "/app.js":
                self._file(EDITOR_DIR / "app.js", "text/javascript; charset=utf-8")
            elif route == "/style.css":
                self._file(EDITOR_DIR / "style.css", "text/css; charset=utf-8")
            elif route == "/vendor/exsurge.js":
                self._file(EDITOR_DIR / "vendor" / "exsurge.js",
                           "text/javascript; charset=utf-8")
            elif route == "/api/config":
                self._json({"source_dir": CONFIG.source_dir,
                            "export_dir": CONFIG.export_dir})
            elif route == "/api/files":
                self.api_files()
            elif route == "/api/image":
                self.api_image()
            elif route == "/api/overlay":
                self.api_overlay()
            elif route == "/api/partials":
                self.api_partials()
            elif route == "/api/neumes":
                self.api_neumes()
            else:
                self._error("not found", 404)
        except (PermissionError, ValueError) as exc:
            self._error(str(exc))
        except BrokenPipeError:
            pass
        except Exception as exc:  # surfaced to the client, not swallowed
            self._error(f"{type(exc).__name__}: {exc}", 500)

    def do_POST(self):
        route = urllib.parse.urlparse(self.path).path
        try:
            if route == "/api/config":
                self.api_set_config()
            elif route == "/api/pdf/render":
                self.api_pdf_render()
            elif route == "/api/detect":
                self.api_detect()
            elif route == "/api/export":
                self.api_export()
            elif route == "/api/status":
                self.api_status()
            else:
                self._error("not found", 404)
        except (PermissionError, ValueError) as exc:
            self._error(str(exc))
        except BrokenPipeError:
            pass
        except Exception as exc:
            self._error(f"{type(exc).__name__}: {exc}", 500)

    # -- endpoints --------------------------------------------------------

    def _source_dir(self) -> Path:
        if not CONFIG.source_dir:
            raise ValueError("no source folder selected")
        path = Path(CONFIG.source_dir)
        if not path.is_dir():
            raise ValueError(f"source folder does not exist: {path}")
        return path

    def _export_dir(self) -> Path:
        if not CONFIG.export_dir:
            raise ValueError("no export folder selected")
        path = Path(CONFIG.export_dir)
        if not path.is_dir():
            raise ValueError(f"export folder does not exist: {path}")
        return path

    def api_set_config(self):
        body = self._body()
        for key in ("source_dir", "export_dir"):
            if key in body:
                value = str(body[key]).strip()
                if value and not Path(value).is_dir():
                    raise ValueError(f"not a folder: {value}")
                setattr(CONFIG, key, value)
        CONFIG.save()
        self._json({"source_dir": CONFIG.source_dir, "export_dir": CONFIG.export_dir})

    def api_files(self):
        source = self._source_dir()
        rows = read_index(source)

        files = []
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix not in IMAGE_SUFFIXES and suffix != ".pdf":
                continue
            rel = path.relative_to(source).as_posix()
            # `<pages>_raw` holds the untouched originals of pages that were
            # straightened in place. They are kept so the correction can be
            # undone or compared, but offering them for transcription is a
            # trap: they are the same pages, read worse.
            if any(part.endswith(BACKUP_SUFFIX) for part in path.parts[:-1]):
                continue
            row = rows.get(rel, {})
            files.append({
                "name": rel,
                "kind": "pdf" if suffix == ".pdf" else "image",
                "source": row.get("source", ""),
                "status": row.get("status", "pending"),
                "export": row.get("export", ""),
                "folder": path.parent.as_posix(),
                "file": path.name,
            })

        self._attach_page_context(files)
        for entry in files:
            entry.pop("folder", None)
            entry.pop("file", None)
        self._json({"files": files})

    def _attach_page_context(self, files: list[dict]) -> None:
        """Add the printed page number and GregoBase's listing to each file.

        Resolved per folder, because the printed-page offset is a property of
        one batch of photographs rather than of the source directory. Files
        whose folder has no pages.json simply carry no page — the editor shows
        that as unknown rather than guessing.
        """
        by_folder: dict[str, list[dict]] = {}
        for entry in files:
            by_folder.setdefault(entry["folder"], []).append(entry)

        for folder_name, entries in by_folder.items():
            folder = Path(folder_name)
            pages = printed_pages(folder)
            book = page_book(folder)
            listings = gregobase_for_pages(book, list(pages.values())) if book else {}
            for entry in entries:
                page = pages.get(entry["file"])
                entry["book"] = book
                entry["printed_page"] = page
                entry["gregobase"] = listings.get(page, []) if page else []

    def api_image(self):
        query = self._query()
        path = resolve_in(self._source_dir(), query.get("path", ""))
        suffix = path.suffix.lower()
        types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                 ".tif": "image/tiff", ".tiff": "image/tiff",
                 ".bmp": "image/bmp", ".webp": "image/webp"}
        if suffix not in types:
            raise ValueError(f"not an image: {query.get('path')}")
        self._file(path, types[suffix])

    def api_overlay(self):
        query = self._query()
        rel = query.get("path", "")
        path = resolve_in(self._source_dir(), rel)
        cache_key = re.sub(r"[^A-Za-z0-9]+", "_", rel)
        overlay = make_overlay(path, cache_key)
        self._file(overlay, "image/png")

    def api_pdf_render(self):
        body = self._body()
        pdf = resolve_in(self._source_dir(), body.get("path", ""))
        if pdf.suffix.lower() != ".pdf":
            raise ValueError("not a pdf")
        pages = render_pdf(pdf)
        self._json({"pages": pages})

    def api_detect(self):
        body = self._body()
        path = resolve_in(self._source_dir(), body.get("path", ""))
        self._json(run_detection(path))

    def api_neumes(self):
        """The character database, for the viewer's click-to-identify panel.

        Served straight from pipeline/data so the descriptions the viewer
        shows and the cues the engine is built on cannot drift apart — there
        is one file, not a copy.
        """
        path = PROJECT_ROOT / "pipeline" / "data" / "neumes.json"
        if not path.exists():
            self._error("neume database not found", 404)
            return
        payload = json.loads(path.read_text(encoding="utf-8"))

        # What the classifier can actually report, and how well it scored —
        # so the panel can say "not recognised" honestly rather than
        # implying every documented kind is detectable.
        try:
            from pipeline import noteshapes
            meta_path = noteshapes.TEMPLATE_META
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                payload["_recognition"] = {
                    "kinds": sorted(meta.get("head", {})),
                    "measured": meta.get("measured", {}),
                }
            from pipeline import accidentals as acc_mod
            if acc_mod.TEMPLATE_META.exists():
                acc_meta = json.loads(
                    acc_mod.TEMPLATE_META.read_text(encoding="utf-8"))
                payload.setdefault("_recognition", {})["accidentals"] = {
                    kind: entry.get("measured", {})
                    for kind, entry in acc_meta.get("kinds", {}).items()
                }
        except Exception:
            pass    # the panel degrades to descriptions only
        self._json(payload)

    def api_partials(self):
        export_dir = self._export_dir()
        source = self._source_dir()
        rows = read_index(source)
        partials = sorted(
            {row["export"] for row in rows.values()
             if row.get("status") == "partial" and row.get("export")}
        )
        # Only offer files that still exist.
        partials = [p for p in partials if (export_dir / p).exists()]
        self._json({"partials": partials})

    def api_export(self):
        body = self._body()
        source = self._source_dir()
        export_dir = self._export_dir()

        raw_name = body.get("raw", "").strip()
        source_label = body.get("source", "").strip()
        gabc_text = body.get("gabc", "")
        carries_over = bool(body.get("carries_over", False))
        continue_into = body.get("continue_into", "").strip()
        continue_mode = body.get("continue_mode", "append")

        if not raw_name:
            raise ValueError("missing raw file name")
        if not source_label:
            # The user asked for this to be mandatory: the index is only
            # useful if every row says where the chant came from.
            raise ValueError("Source (book + page) is required before export")
        if not gabc_text.strip():
            raise ValueError("nothing to export: the GABC editor is empty")

        if continue_into:
            # Continuing an existing partial chant.
            export_name = safe_export_name(continue_into)
            target = export_dir / export_name
            if not target.exists():
                raise ValueError(f"partial file not found: {export_name}")
            with _LOCK:
                existing = target.read_text(encoding="utf-8")
                if continue_mode == "prepend":
                    merged = gabc_text.rstrip() + "\n" + existing.lstrip()
                else:
                    merged = existing.rstrip() + "\n" + gabc_text.lstrip()
                target.write_text(merged, encoding="utf-8")
        else:
            export_name = safe_export_name(
                body.get("export_name", "") or Path(raw_name).stem
            )
            target = export_dir / export_name
            with _LOCK:
                target.write_text(gabc_text, encoding="utf-8")

        # Status: partial while the chant continues; exported otherwise. The
        # raw page's own continuation rows keep pointing at the shared file.
        status = "partial" if carries_over else "exported"
        row = update_index(source, raw_name,
                           source=source_label, status=status, export=export_name)

        # If this export completed a chant that earlier pages contributed to,
        # flip those rows from partial to exported as well.
        if continue_into and not carries_over:
            with _LOCK:
                rows = read_index(source)
                for other in rows.values():
                    if other["export"] == export_name and other["status"] == "partial":
                        other["status"] = "exported"
                write_index(source, rows)

        self._json({"row": row, "export_path": str(target)})

    def api_status(self):
        body = self._body()
        source = self._source_dir()
        raw_name = body.get("raw", "").strip()
        status = body.get("status", "").strip()
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}; expected one of {sorted(STATUSES)}")
        row = update_index(source, raw_name, status=status)
        # index.md is this folder's record; book_page is the whole book's. Both
        # get the news, so `progress.py status` reflects work done here.
        raw_path = source / raw_name
        record_page_status(raw_path.parent, raw_path.name, status)
        self._json({"row": row})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # PORT lets a supervising tool place us on a free port; the default
    # is what "Run Chant Scanner.bat" and the docs assume.
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("PORT", 8531)))
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"chant viewer: http://{args.host}:{args.port}")
    print(f"source folder: {CONFIG.source_dir or '(not set)'}")
    print(f"export folder: {CONFIG.export_dir or '(not set)'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

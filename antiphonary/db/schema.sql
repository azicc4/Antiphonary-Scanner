-- Antiphonary Scanner schema.
--
-- Two halves, deliberately kept separate:
--
--   gregobase_*  mirrors the upstream GregoBase MySQL schema so the CC0 dump
--                imports row-for-row. Treat these tables as read-only reference
--                data; re-importing the dump replaces them wholesale.
--
--   chant, *     our own records: one row per chant we recognise from a photo,
--                carrying both candidate transcriptions and the human decision
--                between them.
--
-- Nothing in our tables overwrites anything in the gregobase_* tables, and the
-- provenance of every stored GABC stays recoverable — which matters for
-- licensing (CC0 corpus vs. our own transcription) as much as for accuracy
-- measurement.

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Upstream GregoBase mirror (CC0)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS gregobase_chants (
    id            INTEGER PRIMARY KEY,
    cantusid      TEXT,
    version       TEXT,
    incipit       TEXT,
    initial       INTEGER,
    office_part   TEXT,      -- upstream column is "office-part"
    mode          TEXT,
    mode_var      TEXT,
    transcriber   TEXT,
    commentary    TEXT,
    headers       TEXT,      -- present in the dump, absent from the structure file
    -- Upstream stores this column JSON-encoded: a JSON string for ordinary
    -- chants, or a JSON array of ["tex"|"gabc", content] segments for chants
    -- that interleave raw TeX. `gabc` holds the decoded GABC text (real
    -- newlines, real accented Latin); `gabc_raw` preserves the dump value.
    gabc          TEXT,
    gabc_raw      TEXT,
    has_tex       INTEGER,   -- 1 when the upstream value carried TeX segments
    gabc_verses   TEXT,
    tex_verses    TEXT,
    remarks       TEXT,
    copyrighted   INTEGER,   -- when 1, upstream withholds the GABC
    duplicateof   INTEGER
);

CREATE TABLE IF NOT EXISTS gregobase_sources (
    id          INTEGER PRIMARY KEY,
    year        INTEGER,
    period      TEXT,
    editor      TEXT,
    title       TEXT,
    description TEXT,
    caption     TEXT,
    pages       TEXT,
    urls        TEXT
);

-- The load-bearing table: maps a chant to (source, page), which is what lets us
-- know which chants a photographed page should contain.
CREATE TABLE IF NOT EXISTS gregobase_chant_sources (
    chant_id  INTEGER NOT NULL,
    source    INTEGER NOT NULL,
    page      TEXT    NOT NULL,
    sequence  INTEGER,
    extent    INTEGER,
    PRIMARY KEY (chant_id, source, page)
);

CREATE TABLE IF NOT EXISTS gregobase_tags (
    id  INTEGER PRIMARY KEY,
    tag TEXT UNIQUE
);

CREATE TABLE IF NOT EXISTS gregobase_chant_tags (
    chant_id INTEGER NOT NULL,
    tag_id   INTEGER NOT NULL,
    PRIMARY KEY (chant_id, tag_id)
);

-- page is TEXT upstream (it can carry values like "12b"), so page lookups are
-- normalised through a numeric column we derive at import time.
CREATE TABLE IF NOT EXISTS gregobase_page_index (
    source      INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    page_raw    TEXT    NOT NULL,
    chant_id    INTEGER NOT NULL,
    sequence    INTEGER,
    PRIMARY KEY (source, page_raw, chant_id)
);

CREATE INDEX IF NOT EXISTS idx_page_index_lookup
    ON gregobase_page_index (source, page_number);

CREATE INDEX IF NOT EXISTS idx_chants_incipit
    ON gregobase_chants (incipit);

-- ---------------------------------------------------------------------------
-- Our records
-- ---------------------------------------------------------------------------

-- A book we are photographing, tied to its GregoBase source id so page lookups
-- resolve. AR I = source 53, AR II = source 6.
CREATE TABLE IF NOT EXISTS book (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    slug              TEXT UNIQUE NOT NULL,   -- 'ar1' | 'ar2'
    title             TEXT NOT NULL,
    year              INTEGER,
    gregobase_source  INTEGER,
    -- The last printed page, which is the denominator of every coverage
    -- figure. GregoBase does not record it (gregobase_sources.pages is NULL
    -- for both volumes), so it is seeded from an estimate and corrected with
    -- `progress.py set-extent` once the book has been looked at.
    last_page         INTEGER
);

-- Every printed page of a book, photographed or not. This is the to-do list:
-- walking it front to back is the work, and a page is only finished once we
-- have decided what is on it.
--
-- `no-chants` is a real outcome, not a gap: much of both volumes is rubrics,
-- psalmody and index matter. A page GregoBase does not list is therefore not
-- automatically work to do, which is why the page rather than the chant is the
-- unit that gets walked.
CREATE TABLE IF NOT EXISTS book_page (
    book_id     INTEGER NOT NULL REFERENCES book(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    status      TEXT NOT NULL DEFAULT 'todo'
                CHECK (status IN ('todo', 'scanned', 'no-chants', 'done', 'skipped')),
    note        TEXT,
    updated_at  TEXT,
    PRIMARY KEY (book_id, page_number)
);

CREATE INDEX IF NOT EXISTS idx_book_page_status
    ON book_page (book_id, status, page_number);


-- One photographed page. page_number is the printed page number, which is what
-- the GregoBase index keys on — not the photo's ordinal.
CREATE TABLE IF NOT EXISTS page (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id        INTEGER NOT NULL REFERENCES book(id) ON DELETE CASCADE,
    page_number    INTEGER NOT NULL,
    source_photo   TEXT NOT NULL,      -- path under photos/
    processed_path TEXT,               -- path under work/pages/
    staff_json     TEXT,               -- detected staff-line geometry
    processed_at   TEXT,
    UNIQUE (book_id, page_number)
);

-- One chant. Both candidate transcriptions live here side by side; `gabc` holds
-- whichever the user chose (or the only one we have). We never merge them.
CREATE TABLE IF NOT EXISTS chant (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id           INTEGER NOT NULL REFERENCES book(id) ON DELETE CASCADE,
    page_id           INTEGER NOT NULL REFERENCES page(id) ON DELETE CASCADE,
    sequence          INTEGER NOT NULL,   -- ordinal within the page
    incipit           TEXT,
    office_part       TEXT,
    mode              TEXT,

    gabc              TEXT,   -- the accepted transcription
    gabc_vision       TEXT,   -- photo-derived candidate
    gabc_gregobase    TEXT,   -- CC0 corpus candidate, when matched

    -- Which candidate `gabc` came from. NULL until the user decides.
    chosen_basis      TEXT CHECK (chosen_basis IN
                          ('gregobase', 'vision', 'hand-edited')),

    gregobase_chant_id INTEGER,   -- the matched corpus row, if any
    match_score        REAL,      -- incipit fuzzy-match score, 0..100
    vision_confidence  REAL,      -- model's self-reported confidence, 0..1

    -- Set when the two candidates differ at the neume level. NULL means either
    -- no comparison was possible or they agree.
    candidates_differ  INTEGER,

    -- Chants continued from the previous page are one record, not two.
    continues_from     INTEGER REFERENCES chant(id) ON DELETE SET NULL,

    review_status      TEXT NOT NULL DEFAULT 'pending'
                       CHECK (review_status IN ('pending', 'accepted', 'flagged')),
    needs_review       INTEGER NOT NULL DEFAULT 0,
    review_notes       TEXT,

    gabc_path          TEXT,   -- where the .gabc file was written
    created_at         TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at         TEXT NOT NULL DEFAULT (datetime('now')),

    UNIQUE (page_id, sequence)
);

CREATE INDEX IF NOT EXISTS idx_chant_review
    ON chant (review_status, vision_confidence);

CREATE INDEX IF NOT EXISTS idx_chant_page
    ON chant (page_id, sequence);

-- One chant slot on a printed page: seeded from gregobase_page_index, or added
-- by hand when a page turns out to hold a chant GregoBase does not list.
--
-- A NULL gregobase_chant_id is the whole point of this table — it is a hole,
-- and holes are the work. Rows that do carry one start life 'on-gregobase' and
-- stay out of the queue until the later verification pass calls for them.
CREATE TABLE IF NOT EXISTS chant_todo (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    book_id            INTEGER NOT NULL REFERENCES book(id) ON DELETE CASCADE,
    page_number        INTEGER NOT NULL,
    sequence           INTEGER NOT NULL,   -- ordinal within the page
    incipit            TEXT,
    office_part        TEXT,
    gregobase_chant_id INTEGER,            -- NULL = a hole
    chant_id           INTEGER REFERENCES chant(id) ON DELETE SET NULL,
    state              TEXT NOT NULL DEFAULT 'todo'
                       CHECK (state IN ('todo', 'on-gregobase', 'drafted',
                                        'uploaded', 'verified', 'discrepancy',
                                        'skipped')),
    notes              TEXT,
    updated_at         TEXT,
    UNIQUE (book_id, page_number, sequence)
);

CREATE INDEX IF NOT EXISTS idx_chant_todo_state
    ON chant_todo (book_id, state, page_number);

-- One staff system belonging to a chant: the crop we sent to the model, and
-- what came back for it. Keeping this per-system rather than per-chant means a
-- single bad system can be re-recognised without redoing the whole chant.
CREATE TABLE IF NOT EXISTS chant_system (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chant_id    INTEGER NOT NULL REFERENCES chant(id) ON DELETE CASCADE,
    sequence    INTEGER NOT NULL,
    crop_path   TEXT NOT NULL,
    bbox_x      INTEGER, bbox_y INTEGER, bbox_w INTEGER, bbox_h INTEGER,
    clef        TEXT,
    gabc        TEXT,
    confidence  REAL,
    UNIQUE (chant_id, sequence)
);

-- Syllable/neume pairs, kept separately from the GABC string so the alignment
-- check has something to assert against and the editor can highlight a
-- specific pair. A row with a NULL neume or NULL syllable is an alignment
-- mismatch — the most reliable error signal we have.
CREATE TABLE IF NOT EXISTS syllable (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chant_id   INTEGER NOT NULL REFERENCES chant(id) ON DELETE CASCADE,
    system_id  INTEGER REFERENCES chant_system(id) ON DELETE CASCADE,
    sequence   INTEGER NOT NULL,
    text       TEXT,
    neume      TEXT,
    UNIQUE (chant_id, sequence)
);

-- Append-only audit of every recognition attempt and every human decision, so
-- an accepted transcription can always be traced back to the photo and the API
-- call that produced it.
CREATE TABLE IF NOT EXISTS provenance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chant_id   INTEGER NOT NULL REFERENCES chant(id) ON DELETE CASCADE,
    event      TEXT NOT NULL,   -- 'recognized' | 'matched' | 'chosen' | 'edited'
    basis      TEXT,            -- 'gregobase' | 'vision' | 'hand-edited'
    detail     TEXT,            -- JSON: model id, usage, scores, diff summary
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_provenance_chant
    ON provenance (chant_id, created_at);

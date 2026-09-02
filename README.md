# Antiphonary Scanner

A local tool for scanning Gregorian chant source books, so that many pages
worth of chants can be entered quickly and uploaded to GregoBase. It replaces
note-by-note entry: the program recognises the chants and their lyrics, and you
proofread what it read rather than typing it from scratch.

It is aimed at *Antiphonale Romanum* I and II, and at the chants GregoBase does
not have yet.

Everything runs on this machine. The reading is done by ordinary image
processing, not by a cloud service, so a page costs nothing to try and can be
re-read as often as you like.

## Start here

Double-click **`Run Chant Scanner.bat`**. It finds a Python that has the
project's packages, starts the editor, and opens <http://localhost:8531>.

In the editor:

1. **Set the two folders** at the top — where your page images are, and where
   finished GABC should be written. They are remembered between runs.
2. **Pick a page** from the file list. A PDF is rendered to images the first
   time you choose it.
3. **Press Detect.** The page is read and the result appears as GABC, with the
   notes drawn back over the photograph so you can see what it thought.
4. **Fix what is wrong** in the GABC box — it re-renders as you type.
5. **Export.** The chant is written to your export folder.

To see how much of each book is done, and which page you left off on:

```bash
py antiphonary/scripts/progress.py status
```

[docs/workflow.md](antiphonary/docs/workflow.md) describes the page-by-page loop
in full.

## Which folders to use

| Folder | What goes in it |
|---|---|
| `antiphonary/photos/` | **your input.** Drop a PDF or a folder of page images here. Not committed — these are in-copyright Solesmes scans |
| `antiphonary/photos/<name>_pages/` | created for you when a PDF is rendered. These are the images the editor lists |
| `antiphonary/photos/<name>_pages_raw/` | the same pages before straightening, kept as a backup. Hidden from the file list; you can ignore it |
| `antiphonary/gabc-out/` | **your output.** Exported `.gabc` files land here |
| `antiphonary/sample-photos/` | a small public-domain PDF to try the program on without using the real books |
| `antiphonary/work/` | scratch space — rendered previews, caches, evaluation samples. Safe to delete; it is rebuilt on demand |

You can point the editor at any folders you like; the two above are just the
defaults. `photos/index.md` is a hand-kept ledger of which page produced which
export file.

## How it works

A page goes through five stages. Each lives in one module under
`antiphonary/pipeline/`, and each module's docstring is its design note — they
record what was measured and why a thing is done the way it is.

| Stage | Module | What it does |
|---|---|---|
| 1. Preprocess | `preprocess.py` | Binarise the photograph, straighten it, and find the four-line staves. A photographed book slopes, and the slope changes down the page, so the lines are followed rather than assumed level |
| 2. Segment | `segment.py` | Group staves into chants. Staves of one chant sit 3–4 spacings apart; a new chant starts after a gap of 9–13 |
| 3. Read the staff | `staffread.py`, `notes.py`, `noteshapes.py`, `figures.py`, `accidentals.py` | Remove the staff lines, match note heads against templates sized from the staff spacing, read each head's position as a GABC letter, then name its shape (punctum, quilisma, inclinatum…) and the neume it belongs to |
| 4. Read the lyrics | `lyrics.py`, `lexicon.py` | OCR the text under each staff, correct it against a 19,552-word chant vocabulary, split it into syllables, and decide which notes belong to which syllable |
| 5. Write GABC | `gabc.py` | Emit the notation, with the neume separators the reader actually found |

Two things about stage 3 are worth knowing, because they explain most of what
you will see go wrong. Note *positions* are read very reliably — about 98% of
heads are found and 98% of what is found is real. The harder problem is
deciding **which syllable a note belongs to**, especially under a long melisma
where the text is spaced to fit the music rather than the other way round. When
a chant comes out wrong, it is usually the boundaries that slipped, not the
pitches.

There is also a **corpus** of 18,771 CC0 chants from GregoBase in
`antiphonary/db/antiphonary.sqlite`. It is used three ways: to spell-check OCR
against real chant Latin, to tell you what is already uploaded for a given
printed page, and as the gold standard the accuracy scripts measure against.

## How accurate is it

Measured against GregoBase's own transcriptions, scoring a syllable right only
when it carries exactly the right notes:

| Set | Score |
|---|---|
| 180 rendered chants (`work/samples/corpus`) | **86.4%** of syllables |
| 14-chant benchmark (`work/samples/eval`) | **88.2%** |
| 23 photographed AR I pages (`photos/AR I -25_pages`) | **86.0%** of matched syllables |

Re-run these any time:

```bash
py antiphonary/scripts/evaluate_alignment.py --samples antiphonary/work/samples/corpus
py antiphonary/scripts/evaluate_pdf.py
```

Roughly one syllable in seven needs correcting by hand, which is what the
editor is for. The remaining error splits about evenly between lyrics the OCR
never read and notes attached to the wrong syllable. Note detection itself is
good enough that, even with perfect OCR and perfect note-to-syllable
assignment, this design tops out near **94.6%** — so past that point it would
need a different kind of note detector, not more tuning.

Most of what is left is the OCR. Windows has no Latin model, so the lyrics are
read with the English one, which is why it turns *fecimus* into *iecimus* and
*princí-* into *princf-*.

**Installing Italian does not fix this — it was tried and measured.** Italian
shares Latin's alphabet and looked like the obvious substitute, but:

| | corpus | benchmark | AR pages |
|---|---|---|---|
| English (what ships) | **86.4%** | **88.2%** | **86.0%** |
| Italian instead | 85.4% | 87.3% | 85.9% |
| both, merged | 86.4% | 88.2% | 86.0% |

Italian resolves letters better where it reads a word at all, but finds *fewer
words* — syllables found drop from 93.5% to 92.3% — and the words it adds on
top of English sit where English had already found one. Better letters alone
change nothing; the bottleneck is which words get found at all. Any future
language pack should be judged on that, not on how it spells.

## Reading a page with Claude (optional)

`antiphonary/pipeline/recognize.py` sends a page image to the Claude API and
asks for the whole transcription in one shot. It is **not** part of the normal
flow and the editor does not use it. It reads about 90% of syllables correctly
— a little better than the local pipeline — but costs roughly **$1 and up to
ten minutes per chant**, so it is worth reaching for on a page the local reader
struggles with, not for a whole book.

```bash
py antiphonary/pipeline/recognize.py antiphonary/work/samples/eval/10076.png
```

It needs `ANTHROPIC_API_KEY` set. Two things that will otherwise waste your
time, both already handled in the code but worth knowing:

- Thinking counts against the output limit on current models, and one chant can
  spend 45,000 tokens on it. `MAX_TOKENS` is 64,000 for that reason; a smaller
  ceiling silently truncates the reply mid-JSON.
- Antivirus that inspects HTTPS (Avast here) re-signs connections with a
  certificate Python does not trust, so calls fail with
  `CERTIFICATE_VERIFY_FAILED` while `curl` works. `_client()` trusts the Windows
  certificate store to get around it.

## What is where

| | |
|---|---|
| `antiphonary/pipeline/` | the OMR engine, one module per stage — see the table above |
| `antiphonary/editor/` | the review client: a stdlib HTTP server and a vanilla-JS front end |
| `antiphonary/scripts/` | one-purpose CLIs — `build_*` make templates and the lexicon, `evaluate_*` score against GregoBase gold, `verify_*` self-check a module, `progress.py` tracks the walk |
| `antiphonary/db/` | the SQLite schema, its access layer, and the printed-page mapping |
| `antiphonary/corpus/` | the CC0 GregoBase dump and the importer that reads it without MySQL |
| `antiphonary/prompts/` | the system prompt used by `recognize.py` |
| `antiphonary/docs/` | the progress checklists and the GregoBase snapshots, both generated |

After changing anything under `pipeline/`, run the self-checks:

```bash
py antiphonary/scripts/verify_modules.py
```

## Progress

- [Summary](antiphonary/docs/progress/summary.md) — both volumes at a glance
- [Antiphonale Romanum I](antiphonary/docs/progress/ar1.md) · [II](antiphonary/docs/progress/ar2.md)
- [GregoBase snapshots](antiphonary/docs/gregobase/README.md) — what is already uploaded

Everything under `docs/progress/` and `docs/gregobase/` is generated. Record
progress with `progress.py mark`, not by editing those files.

## Setup

```bash
py -m pip install -r antiphonary/requirements.txt
py antiphonary/corpus/import_gregobase.py --download   # builds db/antiphonary.sqlite
py antiphonary/scripts/progress.py sync
```

Use `py`, not `python`: in Git Bash `python` resolves to Inkscape's bundled
interpreter, which lacks both the project's packages and CA certificates.

## Licensing

GregoBase transcriptions are CC0 and mirrored in the `gregobase_*` tables. Our
own transcriptions live in separate tables so the provenance of every GABC
string stays recoverable. The photographs are of in-copyright Solesmes editions
and are not committed.

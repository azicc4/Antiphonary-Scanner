# Working through the books

The goal is to get Antiphonale Romanum I and II onto GregoBase. The books are
walked front to back, one printed page at a time, and every page has exactly one
of three outcomes:

| Outcome | What it means | How to record it |
|---|---|---|
| no chants | rubrics, psalmody, index matter — most pages | `progress.py mark <book> <page> --status no-chants` |
| already on GregoBase | someone has uploaded it; nothing to transcribe | nothing — it is already marked `on-gregobase` |
| a hole | the page holds a chant GregoBase does not have | transcribe it, then `progress.py mark-chant <id> --state uploaded` |

Holes are the work. The other two outcomes only have to be recorded so the walk
can be resumed later.

## Where you left off

```bash
py scripts/progress.py status
```

Prints coverage for both volumes and the lowest page not yet settled — that is
where you left off. It is derived from the page statuses rather than stored, so
it cannot drift out of step with the work.

```bash
py scripts/progress.py next ar1
```

Names that page and lists what GregoBase has for it.

## The loop

1. `py scripts/progress.py next ar1` — see the page and what is expected on it.
2. Open that page in the editor (`Run Chant Scanner.bat`). The bar above the
   page repeats what GregoBase holds, or says it holds nothing.
3. Most pages need no transcription, and the two blue buttons under the editor's
   export controls settle them in one click:

   | Button | Means | Page becomes |
   |---|---|---|
   | **Skip — Grego Done** | GregoBase already holds what is printed here | `done` |
   | **Skip — No Chant** | no chant notation on this page at all | `no-chants` |

4. If something *is* missing, transcribe it, export the `.gabc`, upload it to
   GregoBase, then record it:
   ```bash
   py scripts/progress.py hole ar1 26 --incipit "Ecce nomen Domini" --usage an
   py scripts/progress.py mark-chant <id> --state uploaded
   py scripts/progress.py mark ar1 26 --status done
   ```

The same thing from the command line, which is quicker for long stretches
because of `--through`:

```bash
py scripts/progress.py mark ar1 120 --status no-chants --through 138
py scripts/progress.py mark ar1 26 --status done
```

Whichever way you record it, both `index.md` and the database are updated, and a
decision never gets downgraded — marking a page `done` and then opening it again
leaves it `done`.

## Photographs and printed pages

`page_007.png` is a photo ordinal; everything else keys on the *printed* page
number. Each folder of photographs carries a `pages.json` that relates the two:

```bash
py scripts/progress.py map-photos "photos/AR I -25_pages" --book ar1 --last-page 25
py scripts/progress.py import-photos "photos/AR I -25_pages" --confirm
```

`map-photos` prints the whole mapping. **Check it against the photographs before
passing `--confirm`** — a wrong offset silently points every GregoBase lookup at
the wrong page, and nothing downstream will notice. `import-photos` refuses to
run without `--confirm` for that reason.

The number in a folder name like `AR I -25_pages` is where the batch *stops*,
not where it starts: that folder holds 23 photographs running from printed page
3 to printed page 25. Pass `--first-page` instead if a batch is named the other
way round.

If the photographs drift out of step partway through — a page missed, a plate
unnumbered — re-base the count from that image forward:

```bash
py scripts/progress.py map-photos "photos/..." --book ar1 --first-page 3 --anchor page_012.png=38
```

## Correcting a book's length

`last_page` starts as an estimate (AR I 700, AR II 800) because GregoBase does
not record how long either volume is. It is the denominator of every coverage
figure, so correct it once you have the book open:

```bash
py scripts/progress.py set-extent ar1 --last-page 712
```

Shrinking only removes pages you have not touched.

## Keeping up with GregoBase

Other people upload too. Re-run the snapshot whenever you want to know what has
changed — it is two HTTP requests, and it reports every entry added or removed
since the last run:

```bash
py scripts/refresh_gregobase_index.py
py scripts/progress.py sync
```

See [docs/gregobase/README.md](gregobase/README.md).

## A note on the interpreter

Use `py`, not `python`. In Git Bash `python` resolves to Inkscape's bundled
interpreter, which has no CA certificates and cannot reach gregobase.selapa.net.

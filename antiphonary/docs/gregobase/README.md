# The GregoBase snapshots

GregoBase publishes what it holds for each printed source as a plain table:

- [Antiphonale Romanum I](https://gregobase.selapa.net/source.php?id=53) — source 53
- [Antiphonale Romanum II](https://gregobase.selapa.net/source.php?id=6) — source 6

`py scripts/refresh_gregobase_index.py` fetches both (two requests, a second
apart) and writes:

| File | What it is |
|---|---|
| `snapshot.json` | every entry, and the baseline the next run diffs against |
| `ar1-source-53.md` | the readable record for AR I |
| `ar2-source-6.md` | the readable record for AR II |

It also inserts into `gregobase_page_index` any (source, page, chant) pair the
live site has and the imported dump lacks, and reports everything it changed.

## Why not just use the dump

`corpus/gregobase_online.sql` is the CC0 upstream dump, and it is the right
place to get GABC from — but it is a point-in-time copy. When this was first
run, the dump held 118 AR I entries and 340 AR II entries against the live
site's 122 and 350, and eight of the missing chants had no corpus row at all
because they were uploaded after the dump was taken.

The snapshot is therefore the authority on *which chants exist and where*, and
the dump is the authority on *what their GABC is*. Neither replaces the other.

The [GregoBaseCorpus](https://github.com/bacor/gregobasecorpus) release is not
an option for either job: the latest is v0.4 from July 2020, and AR I's chants
were added in August 2021.

## Things the listing really does contain

All three of these occur and are handled rather than treated as errors:

- **No office-part.** AR I #18118 *Populo qui ambulabat* has an empty usage code.
- **No incipit.** AR II #7646 has none at all.
- **No page number.** AR II #19546 *Homo iste* is listed with an empty page cell.
  It cannot go in the page index, so the refresh reports it for placing by hand
  with `progress.py hole ar2 <page>`.

If the parse ever finds fewer entries than there are chant links on the page it
fails outright rather than recording a short list — a silently truncated
snapshot would read as "GregoBase has nothing here" and cause duplicate uploads.

## Chants newer than the dump

When the live listing names a chant the corpus does not have, the refresh
records a stub row carrying just its incipit and office-part, so the page still
shows what is on it. To get their GABC, re-import:

```bash
py corpus/import_gregobase.py --download
py scripts/refresh_gregobase_index.py      # always follow an import with this
py scripts/progress.py sync
```

The importer replaces the `gregobase_*` tables wholesale — stub rows included,
which is how they get their real GABC. It also rebuilds `gregobase_page_index`
from scratch out of `gregobase_chant_sources`, so **it discards the entries the
refresh added**. Re-running the refresh afterwards puts back anything the new
dump still does not have. Your own progress in `book_page` and `chant_todo` is
untouched by any of this.

## Licensing

GregoBase transcriptions are released CC0. The `gregobase_*` tables mirror them
and are kept strictly separate from our own transcriptions, so the provenance of
every stored GABC stays recoverable — see the header of `db/schema.sql`.

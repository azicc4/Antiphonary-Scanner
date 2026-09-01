"""Verify the imported GregoBase corpus.

Checks the things the rest of the pipeline depends on: that both Antiphonale
sources loaded, that their page indexes resolve, and that GABC values were
decoded out of their JSON wrapper rather than stored as escape sequences.

Usage:
    python scripts/verify_corpus.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import store  # noqa: E402


def main() -> int:
    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {label}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures.append(label)

    with store.session() as conn:
        print("corpus tables")
        total = conn.execute("SELECT COUNT(*) n FROM gregobase_chants").fetchone()["n"]
        check("chants imported", total > 15000, f"{total:,} rows")

        sources = conn.execute("SELECT COUNT(*) n FROM gregobase_sources").fetchone()["n"]
        check("sources imported", sources > 50, f"{sources} rows")

        print("\nAntiphonale Romanum sources")
        for slug, expected_id in (("ar1", 53), ("ar2", 6)):
            book = store.get_book(conn, slug)
            src = conn.execute(
                "SELECT title, year FROM gregobase_sources WHERE id = ?",
                (book["gregobase_source"],),
            ).fetchone()
            check(
                f"{slug} source row present",
                src is not None and book["gregobase_source"] == expected_id,
                f"{src['title']} ({src['year']})" if src else "missing",
            )

            indexed = conn.execute(
                "SELECT COUNT(DISTINCT chant_id) n FROM gregobase_page_index WHERE source = ?",
                (book["gregobase_source"],),
            ).fetchone()["n"]
            check(f"{slug} page index populated", indexed > 50, f"{indexed} chants")

            with_gabc = conn.execute(
                """
                SELECT COUNT(DISTINCT i.chant_id) n
                FROM gregobase_page_index i
                JOIN gregobase_chants c ON c.id = i.chant_id
                WHERE i.source = ? AND c.gabc IS NOT NULL AND c.gabc != ''
                """,
                (book["gregobase_source"],),
            ).fetchone()["n"]
            check(f"{slug} gold transcriptions available", with_gabc > 50, f"{with_gabc} chants")

        print("\nGABC decoding")
        undecoded = conn.execute(
            "SELECT COUNT(*) n FROM gregobase_chants WHERE gabc LIKE '%' || char(92) || 'u00%'"
        ).fetchone()["n"]
        check("no literal unicode escapes left", undecoded == 0, f"{undecoded} rows")

        wrapped = conn.execute(
            "SELECT COUNT(*) n FROM gregobase_chants "
            "WHERE gabc LIKE '\"%' OR gabc LIKE '[[%'"
        ).fetchone()["n"]
        check("no JSON wrappers left", wrapped == 0, f"{wrapped} rows")

        accented = conn.execute(
            "SELECT COUNT(*) n FROM gregobase_chants WHERE gabc LIKE '%é%' OR gabc LIKE '%æ%'"
        ).fetchone()["n"]
        check("accented Latin decoded", accented > 1000, f"{accented:,} rows")

        raw_kept = conn.execute(
            "SELECT COUNT(*) n FROM gregobase_chants WHERE gabc_raw IS NOT NULL"
        ).fetchone()["n"]
        check("raw values preserved", raw_kept > 15000, f"{raw_kept:,} rows")

        print("\npage lookup spot-check")
        page45 = store.chants_on_page(conn, "ar2", 45)
        incipits = [r["incipit"] for r in page45]
        check(
            "AR II p.45 returns the O antiphons",
            len(page45) == 3 and all(i.startswith("O ") for i in incipits),
            ", ".join(incipits),
        )
        if page45:
            sample = page45[0]["gabc"] or ""
            check(
                "returned GABC looks like GABC",
                "(" in sample and ")" in sample,
                sample[:60].replace("\n", " "),
            )

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {', '.join(failures)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

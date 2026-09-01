"""Render a PDF and work out which of its pages carry chant notation.

A chant book is not chant on every page: there are title pages, indexes,
rubrics and prayers set as plain text. Feeding those to a transcriber wastes
effort and invites confident nonsense, so pages are classified first.

The test is the same staff detection the photo pipeline uses: a page carries
notation when four-line staves are found on it, with regular line spacing.
That is a structural test rather than a guess about content, and it reports
how many systems each page holds — which is also the expected chant-fragment
count for the segmentation stage.

Usage:
    python scripts/ingest_pdf.py sample-photos/Jubilate-Deo.pdf
    python scripts/ingest_pdf.py sample-photos/Jubilate-Deo.pdf --dpi 300
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import preprocess  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "work" / "pdf"

# A page needs at least this much staff regularity to count as notation; a
# stray rule or an underlined heading can produce one spurious "staff".
MIN_STAVES = 1
MIN_CONFIDENCE = 0.80


def render(pdf_path: Path, out_dir: Path, dpi: int) -> list[Path]:
    """Render every page to PNG, returning the paths in order."""
    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    document = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0

    paths: list[Path] = []
    for index in range(len(document)):
        page = document[index]
        image = page.render(scale=scale).to_pil().convert("L")
        path = out_dir / f"page_{index + 1:03d}.png"
        image.save(path)
        paths.append(path)
    return paths


def classify(image_path: Path) -> dict:
    """Decide whether a rendered page carries chant notation."""
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {"page_image": image_path.name, "error": "unreadable"}

    binary = preprocess.sauvola_threshold(gray)
    staves, warnings = preprocess.detect_staves(binary)

    solid = [s for s in staves if s.confidence >= MIN_CONFIDENCE]
    has_chant = len(solid) >= MIN_STAVES

    return {
        "page_image": image_path.relative_to(PROJECT_ROOT).as_posix(),
        "width": int(gray.shape[1]),
        "height": int(gray.shape[0]),
        "staves_detected": len(staves),
        "staves_confident": len(solid),
        "line_spacing": round(float(np.median([s.spacing for s in solid])), 1) if solid else 0.0,
        "has_chant": has_chant,
        "warnings": warnings,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--skip-render", action="store_true",
                        help="reuse pages already rendered under --out")
    args = parser.parse_args(argv)

    out_dir = args.out.resolve() / args.pdf.stem
    pages_dir = out_dir / "pages"

    if args.skip_render and pages_dir.exists():
        pages = sorted(pages_dir.glob("page_*.png"))
        print(f"reusing {len(pages)} rendered page(s) in {pages_dir}")
    else:
        print(f"rendering {args.pdf.name} at {args.dpi} dpi")
        pages = render(args.pdf, pages_dir, args.dpi)
        print(f"rendered {len(pages)} page(s)")

    print("\nclassifying pages\n")
    results = []
    for i, page in enumerate(pages, 1):
        info = classify(page)
        info["page"] = i
        results.append(info)

        mark = "CHANT" if info.get("has_chant") else "text "
        print(
            f"  p{i:>3}  {mark}  staves={info.get('staves_confident', 0):>2}"
            f"  spacing={info.get('line_spacing', 0):>5.1f}"
        )

    chant_pages = [r["page"] for r in results if r.get("has_chant")]
    total_systems = sum(r.get("staves_confident", 0) for r in results)

    summary = {
        "pdf": str(args.pdf),
        "dpi": args.dpi,
        "page_count": len(results),
        "chant_pages": chant_pages,
        "total_staff_systems": total_systems,
        "pages": results,
    }
    manifest = out_dir / "pages.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"pages with notation : {len(chant_pages)}/{len(results)}")
    print(f"staff systems total : {total_systems}")
    print(f"chant pages         : {chant_pages}")
    print(f"manifest            : {manifest.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 1: Render PDF pages to portrait-normalized PNG images at 180 DPI."""

import argparse
import json
import time
from pathlib import Path

import pymupdf
from PIL import Image


def render_pdf(
    pdf_path: Path, out_dir: Path, dpi: int = 180, max_pages: int | None = None
) -> list[dict]:
    """Render each page of a PDF to a portrait-normalized PNG."""
    doc = pymupdf.open(pdf_path)
    doc_id = pdf_path.stem
    doc_out_dir = out_dir / doc_id
    doc_out_dir.mkdir(parents=True, exist_ok=True)

    # PyMuPDF's default resolution is 72 DPI, so scale by dpi / 72.
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    total_pages = min(len(doc), max_pages) if max_pages else len(doc)
    records = []
    for page_idx in range(total_pages):
        page = doc[page_idx]
        pix = page.get_pixmap(matrix=matrix, alpha=False)

        # Convert raw RGB buffer to a PIL Image for orientation check and saving.
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

        # Normalize landscape pages to portrait so downstream patch grids stay consistent.
        rotated = False
        if img.width > img.height:
            img = img.rotate(90, expand=True)
            rotated = True

        page_num = page_idx + 1  # 1-indexed page number for human-readable citations
        img_path = doc_out_dir / f"page_{page_num:04d}.png"
        img.save(img_path, format="PNG")

        records.append(
            {
                "doc_id": doc_id,
                "source_pdf": str(pdf_path),
                "page_num": page_num,
                "image_path": str(img_path),
                "width": img.width,
                "height": img.height,
                "dpi": dpi,
                "rotated_to_portrait": rotated,
            }
        )

    doc.close()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Render PDFs to 180 DPI portrait PNGs.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/pdfs"),
        help="Path to a PDF file or a directory of PDFs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/pages"),
        help="Directory to save rendered page images and manifest.json.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="Target render DPI.")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional cap on pages rendered per PDF (useful for Colab T4 budgets).",
    )
    args = parser.parse_args()

    if args.input.is_file():
        pdf_files = [args.input]
    elif args.input.is_dir():
        pdf_files = sorted(args.input.glob("*.pdf"))
    else:
        raise FileNotFoundError(f"Input path not found: {args.input}")

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    all_records = []
    for pdf_path in pdf_files:
        records = render_pdf(pdf_path, args.output, dpi=args.dpi, max_pages=args.max_pages)
        all_records.extend(records)
        print(f"Rendered {len(records):3d} pages -> {pdf_path.name}")

    elapsed = time.perf_counter() - start
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")

    print(
        f"\nDone: {len(pdf_files)} PDF(s), {len(all_records)} pages in {elapsed:.2f}s "
        f"({elapsed / len(all_records):.3f}s/page). Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()


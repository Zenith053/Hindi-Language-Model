"""
Thin entrypoint: image/PDF path(s) -> JSONL, one record per page, using the
layout-aware pipeline in layout_ocr.py.

Usage:
    myenv/bin/python ocr_pipeline/cli.py --source samadiya_mithila \\
        --out out.jsonl page1.png page2.png ...
    myenv/bin/python ocr_pipeline/cli.py --source samadiya_mithila \\
        --out out.jsonl --pdf newspaper.pdf
"""

import argparse
import json
import sys

from PIL import Image

from layout_ocr import LayoutAwareOCR


def load_pdf_pages(pdf_path: str) -> list[Image.Image]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_path)
    return [page.render(scale=2.0).to_pil() for page in pdf]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", nargs="*", help="page image files")
    ap.add_argument("--pdf", help="a PDF whose pages are each OCR'd")
    ap.add_argument("--source", required=True, help="source name for the JSONL records")
    ap.add_argument("--url", default="", help="url/provenance to attach to every record")
    ap.add_argument("--out", required=True, help="output JSONL path")
    args = ap.parse_args()

    pages: list[Image.Image] = []
    if args.pdf:
        print(f"Rendering pages from {args.pdf} ...", file=sys.stderr)
        pages.extend(load_pdf_pages(args.pdf))
    for path in args.images:
        pages.append(Image.open(path).convert("RGB"))

    if not pages:
        ap.error("no input pages -- pass image paths and/or --pdf")

    print(f"Loading Surya models ...", file=sys.stderr)
    ocr = LayoutAwareOCR()

    with open(args.out, "w", encoding="utf-8") as out_f:
        for i, page in enumerate(pages, 1):
            print(f"[{i}/{len(pages)}] OCR ...", file=sys.stderr)
            rec = ocr.ocr_page(page, source=args.source, url=args.url)
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  {rec['words']} words", file=sys.stderr)

    print(f"Wrote {len(pages)} record(s) to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

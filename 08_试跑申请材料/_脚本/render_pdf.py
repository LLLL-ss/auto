"""Render each PDF page to PNG, print its text layer, and extract embedded images.

usage: python -I render_pdf.py <pdf> <page_png_dir> <png_prefix> <image_dir>
"""
import os
import sys

import fitz  # PyMuPDF

sys.stdout.reconfigure(encoding="utf-8")
pdf_path, page_dir, prefix, img_dir = sys.argv[1:5]
os.makedirs(page_dir, exist_ok=True)
os.makedirs(img_dir, exist_ok=True)
doc = fitz.open(pdf_path)
print("pages:", doc.page_count)
seen = set()
for pno, page in enumerate(doc, 1):
    w, h = page.rect.width, page.rect.height
    zoom = min(1.6, 1600 / max(w, h))
    page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(
        os.path.join(page_dir, f"{prefix}{pno:02d}.png"))
    print(f"\n=== page {pno}  {w:.0f}x{h:.0f} pt")
    text = page.get_text("text").strip()
    print(text if text else "(no text layer)")
    for info in page.get_images(full=True):
        xref = info[0]
        if xref in seen:
            continue
        seen.add(xref)
        img = doc.extract_image(xref)
        iw, ih = img["width"], img["height"]
        print(f"  image xref={xref} {iw}x{ih} {img['ext']}")
        if min(iw, ih) >= 200:
            name = f"p{pno:02d}_x{xref}.{img['ext']}"
            with open(os.path.join(img_dir, name), "wb") as f:
                f.write(img["image"])

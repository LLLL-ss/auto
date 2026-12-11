"""Render a deck with PowerPoint (COM): PNG per slide, optional PDF, text-overflow report.

usage: python -I qa_render.py <deck.pptx> <png_dir> [out.pdf]
"""
import os
import sys

import win32com.client

sys.stdout.reconfigure(encoding="utf-8")
deck, png_dir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
pdf = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else None
os.makedirs(png_dir, exist_ok=True)

app = win32com.client.Dispatch("PowerPoint.Application")
was_open = app.Presentations.Count > 0
pres = app.Presentations.Open(deck, True, False, False)  # ReadOnly, Untitled, WithWindow
try:
    for i in range(1, pres.Slides.Count + 1):
        pres.Slides(i).Export(os.path.join(png_dir, f"slide{i}.png"), "PNG", 1600, 900)
        for sh in pres.Slides(i).Shapes:
            if sh.HasTextFrame and sh.TextFrame.HasText:
                bh = sh.TextFrame2.TextRange.BoundHeight
                if bh > sh.Height + 2:
                    t = sh.TextFrame.TextRange.Text[:24].replace("\r", " ")
                    print(f"OVERFLOW slide{i} {sh.Name}: text {bh:.0f}pt > box {sh.Height:.0f}pt | {t}")
    if pdf:
        pres.SaveAs(pdf, 32)
    print("rendered", pres.Slides.Count, "slides")
finally:
    pres.Close()
    if not was_open:
        app.Quit()

"""Dump .docx text (paragraphs + tables, in body order) to UTF-8 text files."""
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn


def iter_block_items(doc):
    body = doc.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield "p", child
        elif child.tag == qn("w:tbl"):
            yield "t", child


def para_text(p_el):
    return "".join(t.text or "" for t in p_el.iter(qn("w:t")))


def para_style(p_el, doc):
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        return ""
    ps = ppr.find(qn("w:pStyle"))
    if ps is None:
        return ""
    sid = ps.get(qn("w:val"))
    try:
        return doc.styles.get_by_id(sid, 1).name if sid else ""
    except Exception:
        return sid or ""


def table_rows(tbl_el):
    rows = []
    for tr in tbl_el.iter(qn("w:tr")):
        cells = []
        for tc in tr.iter(qn("w:tc")):
            cells.append(" ".join(para_text(p) for p in tc.iter(qn("w:p"))).strip())
        rows.append(cells)
    return rows


def dump(path, out):
    doc = Document(path)
    lines = []
    for kind, el in iter_block_items(doc):
        if kind == "p":
            txt = para_text(el).strip()
            if not txt:
                continue
            style = para_style(el, doc)
            prefix = ""
            if style and ("Heading" in style or "标题" in style or style.startswith("heading")):
                prefix = "## [" + style + "] "
            lines.append(prefix + txt)
        else:
            lines.append("[TABLE]")
            for r in table_rows(el):
                lines.append(" | ".join(r))
            lines.append("[/TABLE]")
    # count images
    n_img = sum(1 for r in doc.part.rels.values() if "image" in r.reltype)
    lines.append(f"\n[images in document: {n_img}]")
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    print(out, len(lines))


if __name__ == "__main__":
    for src, dst in zip(sys.argv[1::2], sys.argv[2::2]):
        dump(src, dst)

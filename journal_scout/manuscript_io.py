"""Read a manuscript file (.pdf, .docx, .txt, .md) into a Manuscript with a simple heuristic."""
from __future__ import annotations

import re
from pathlib import Path

from .models import Manuscript


def read_text(path: str | Path) -> str:
    p = Path(path)
    suf = p.suffix.lower()
    if suf == ".pdf":
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    if suf == ".docx":
        import docx
        return "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
    return p.read_text(encoding="utf-8", errors="replace")


def split_manuscript(text: str, title: str | None = None) -> Manuscript:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    title = title or (lines[0] if lines else "")
    m = re.search(r"\babstract\b[:.\s]*\n?(.*?)(?=\n\s*(key\s*words|keywords|jel|1\.?\s*introduction|introduction)\b)",
                  text, flags=re.I | re.S)
    abstract = re.sub(r"\s+", " ", m.group(1)).strip() if m else " ".join(lines[1:8])
    kw = re.search(r"\bkey\s*words?\s*[:\-—]\s*(.+)", text, flags=re.I)
    keywords = [k.strip() for k in re.split(r"[;,·]", kw.group(1)) if k.strip()][:10] if kw else []
    return Manuscript(title=title, abstract=abstract[:3000], keywords=keywords, full_text=text)


def load_manuscript(path: str | Path, title: str | None = None) -> Manuscript:
    return split_manuscript(read_text(path), title)

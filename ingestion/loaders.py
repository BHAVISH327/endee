from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pypdf import PdfReader


@dataclass(frozen=True)
class LoadedDocument:
    filename: str
    text: str
    content_type: str


def load_text_file(path: Path) -> LoadedDocument:
    text = path.read_text(encoding="utf-8", errors="replace")
    return LoadedDocument(filename=path.name, text=text, content_type="text/plain")


def load_pdf_file(path: Path) -> LoadedDocument:
    reader = PdfReader(str(path))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return LoadedDocument(filename=path.name, text="\n\n".join(parts), content_type="application/pdf")


def load_document(path: Path, content_type: Optional[str] = None) -> LoadedDocument:
    ctype = (content_type or "").lower()
    suffix = path.suffix.lower()
    if ctype == "application/pdf" or suffix == ".pdf":
        return load_pdf_file(path)
    return load_text_file(path)

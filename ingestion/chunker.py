from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Chunk:
    text: str
    start_char: int
    end_char: int


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(
    text: str,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[Chunk]:
    """
    Tokenizer-free chunking that works well for docs/search:
    chunk by characters with sentence-ish boundaries.
    """
    text = _clean_text(text)
    if not text:
        return []

    # Split into paragraphs then re-pack.
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    joined = "\n\n".join(paras)

    chunks: List[Chunk] = []
    i = 0
    n = len(joined)
    while i < n:
        j = min(i + chunk_size, n)

        # try to end at a boundary
        boundary = max(joined.rfind(". ", i, j), joined.rfind("\n\n", i, j))
        if boundary != -1 and boundary > i + int(chunk_size * 0.55):
            j = boundary + 1

        chunk = joined[i:j].strip()
        if chunk:
            chunks.append(Chunk(text=chunk, start_char=i, end_char=j))

        i = max(j - chunk_overlap, i + 1)

    return chunks

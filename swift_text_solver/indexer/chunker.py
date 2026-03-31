from __future__ import annotations

from dataclasses import dataclass

from swift_text_solver.utils.doc_loader import LoadedDocument


@dataclass
class TextChunk:
    source: str
    start: int
    end: int
    text: str


def chunk_text(text: str, source: str, chunk_size: int, overlap: int) -> list[TextChunk]:
    text = text.strip()
    if not text:
        return []
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 4)
    chunks: list[TextChunk] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        piece = text[start:end].strip()
        if piece:
            chunks.append(TextChunk(source=source, start=start, end=end, text=piece))
        if end >= n:
            break
        start = end - overlap
    return chunks


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[TextChunk]:
    out: list[TextChunk] = []
    for doc in documents:
        out.extend(chunk_text(doc.text, doc.source, chunk_size, overlap))
    return out

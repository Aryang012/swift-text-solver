from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from swift_text_solver.utils.logger import get_logger

log = get_logger(__name__)

TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}


@dataclass
class LoadedDocument:
    source: str
    text: str


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        try:
            t = page.extract_text() or ""
        except Exception:  # noqa: BLE001
            t = ""
        parts.append(t)
    return "\n\n".join(parts)


def load_file(path: Path) -> LoadedDocument | None:
    suffix = path.suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return LoadedDocument(source=str(path.resolve()), text=_read_text_file(path))
    if suffix == ".pdf":
        text = _read_pdf(path).strip()
        if not text:
            log.warning("No text extracted from PDF: %s", path)
        return LoadedDocument(source=str(path.resolve()), text=text)
    return None


def load_documents_from_path(path: Path) -> list[LoadedDocument]:
    path = path.resolve()
    out: list[LoadedDocument] = []
    if path.is_file():
        doc = load_file(path)
        if doc:
            out.append(doc)
        return out
    if not path.is_dir():
        log.warning("Path is not a file or directory: %s", path)
        return out
    for p in sorted(path.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            doc = load_file(p)
            if doc and doc.text.strip():
                out.append(doc)
    return out

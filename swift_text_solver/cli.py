from __future__ import annotations

import os
from pathlib import Path

import typer

from swift_text_solver import __version__
from swift_text_solver.indexer.chunker import chunk_documents
from swift_text_solver.indexer.embedder import Embedder
from swift_text_solver.indexer.vector_store import VectorStore
from swift_text_solver.reader.answer_extractor import extract_answer
from swift_text_solver.retriever.semantic_search import SemanticSearch
from swift_text_solver.utils.doc_loader import load_documents_from_path
from swift_text_solver.utils.logger import get_logger

app = typer.Typer(help="Index documents and query with semantic search.")
log = get_logger(__name__)


@app.callback()
def main(version: bool = typer.Option(False, "--version", help="Show version and exit")) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@app.command()
def index(
    path: Path = typer.Argument(..., help="File or directory of documents"),
    store: Path = typer.Option(Path("index.npz"), "--store", "-s", help="Output vector store path"),
    chunk_size: int = typer.Option(512, help="Target chunk size in characters"),
    chunk_overlap: int = typer.Option(64, help="Overlap between chunks"),
) -> None:
    """Build embeddings and save a vector store."""
    docs = load_documents_from_path(path)
    if not docs:
        log.error("No documents loaded from %s", path)
        raise typer.Exit(code=1)
    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=chunk_overlap)
    embedder = Embedder()
    log.info("Embedding %s chunks...", len(chunks))
    vectors = embedder.encode([c.text for c in chunks])
    texts = [c.text for c in chunks]
    meta = [{"source": c.source, "start": c.start, "end": c.end} for c in chunks]
    store.parent.mkdir(parents=True, exist_ok=True)
    VectorStore.save(store, vectors=vectors, texts=texts, meta=meta, model_name=embedder.model_name)
    log.info("Wrote store to %s", store)


@app.command()
def query(
    text: str = typer.Argument(..., help="Question or search text"),
    store: Path = typer.Option(Path("index.npz"), "--store", "-s", help="Vector store path"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    answer_sentences: int = typer.Option(3, "--sentences", help="Sentences in extractive answer"),
) -> None:
    """Run semantic search and print an extractive answer."""
    store_path = store
    if not store_path.is_file():
        log.error("Store not found: %s", store_path)
        raise typer.Exit(code=1)
    vs = VectorStore.load(store_path)
    embedder = Embedder(model_name=vs.model_name)
    search = SemanticSearch(store=vs, embedder=embedder)
    hits = search.search(text, top_k=top_k)
    contexts = [h.text for h in hits]
    answer = extract_answer(text, contexts, embedder=embedder, max_sentences=answer_sentences)
    typer.echo(answer)
    typer.echo("\n--- sources ---")
    for h in hits:
        typer.echo(f"[{h.score:.4f}] {h.meta.get('source', '?')} :: {h.text[:120]}...")


@app.command()
def serve(
    store: Path = typer.Option(Path("index.npz"), "--store", "-s"),
    host: str = typer.Option("127.0.0.1", "--host", metavar="ADDRESS"),
    port: int = typer.Option(8765, "--port", "-p"),
) -> None:
    """Start the HTTP API (FastAPI + uvicorn)."""
    try:
        import uvicorn
    except ImportError as exc:
        raise typer.Exit(code=1) from exc
    store_path = store.resolve()
    if not store_path.is_file():
        log.error("Store not found: %s", store_path)
        raise typer.Exit(code=1)
    os.environ["SWIFT_TEXT_SOLVER_STORE"] = str(store_path)
    uvicorn.run("swift_text_solver.server.app:app", host=host, port=port)


if __name__ == "__main__":
    app()

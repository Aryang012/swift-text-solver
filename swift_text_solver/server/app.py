from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from swift_text_solver.indexer.embedder import Embedder
from swift_text_solver.indexer.vector_store import VectorStore
from swift_text_solver.reader.answer_extractor import extract_answer
from swift_text_solver.retriever.semantic_search import SemanticSearch

load_dotenv()

_STORE_PATH = Path(os.environ.get("SWIFT_TEXT_SOLVER_STORE", "index.npz"))


def _load_search() -> SemanticSearch:
    if not _STORE_PATH.is_file():
        raise FileNotFoundError(f"Vector store not found: {_STORE_PATH}")
    store = VectorStore.load(_STORE_PATH)
    embedder = Embedder(model_name=store.model_name or None)
    return SemanticSearch(store=store, embedder=embedder)


app = FastAPI(title="Swift Text Solver", version="0.1.0")
_search_cache: SemanticSearch | None = None


def get_search() -> SemanticSearch:
    global _search_cache  # noqa: PLW0603
    if _search_cache is None:
        _search_cache = _load_search()
    return _search_cache


def get_embedder() -> Embedder:
    return get_search().embedder


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)


class SearchHitOut(BaseModel):
    text: str
    score: float
    meta: dict


class SearchResponse(BaseModel):
    hits: list[SearchHitOut]


class AnswerRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)
    answer_sentences: int = Field(3, ge=1, le=20)


class AnswerResponse(BaseModel):
    answer: str
    hits: list[SearchHitOut]


@app.get("/health")
def health() -> dict[str, str]:
    path = str(_STORE_PATH.resolve())
    ok = _STORE_PATH.is_file()
    return {"status": "ok" if ok else "no_store", "store": path}


@app.post("/search", response_model=SearchResponse)
def search_post(body: SearchRequest) -> SearchResponse:
    try:
        s = get_search()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    hits = s.search(body.query, top_k=body.top_k)
    return SearchResponse(
        hits=[SearchHitOut(text=h.text, score=h.score, meta=h.meta) for h in hits],
    )


@app.post("/answer", response_model=AnswerResponse)
def answer_post(body: AnswerRequest) -> AnswerResponse:
    try:
        s = get_search()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    hits = s.search(body.query, top_k=body.top_k)
    contexts = [h.text for h in hits]
    embedder = get_embedder()
    answer = extract_answer(body.query, contexts, embedder=embedder, max_sentences=body.answer_sentences)
    return AnswerResponse(
        answer=answer,
        hits=[SearchHitOut(text=h.text, score=h.score, meta=h.meta) for h in hits],
    )

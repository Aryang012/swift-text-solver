from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from swift_text_solver.indexer.embedder import Embedder
from swift_text_solver.indexer.vector_store import VectorStore


@dataclass
class SearchHit:
    text: str
    score: float
    meta: dict[str, Any]


class SemanticSearch:
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if self.store.vectors.shape[0] == 0:
            return []
        q = self.embedder.encode([query])[0]
        mat = self.store.vectors
        scores = mat @ q.astype(np.float32)
        k = min(top_k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        hits: list[SearchHit] = []
        for i in idx:
            meta = self.store.meta[i] if i < len(self.store.meta) else {}
            hits.append(SearchHit(text=self.store.texts[i], score=float(scores[i]), meta=meta))
        return hits

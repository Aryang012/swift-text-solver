from __future__ import annotations

import os

import numpy as np
from sentence_transformers import SentenceTransformer

from swift_text_solver.utils.logger import get_logger

log = get_logger(__name__)

DEFAULT_MODEL = "all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.environ.get("SWIFT_TEXT_SOLVER_EMBED_MODEL", DEFAULT_MODEL)
        log.info("Loading embedding model: %s", self.model_name)
        self._model = SentenceTransformer(self.model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._model.get_sentence_embedding_dimension()), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 32,
        )
        return vectors.astype(np.float32, copy=False)

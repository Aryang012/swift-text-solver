from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class VectorStore:
    vectors: np.ndarray
    texts: list[str]
    meta: list[dict[str, Any]]
    model_name: str

    @classmethod
    def load(cls, path: Path) -> VectorStore:
        data = np.load(path, allow_pickle=True)
        vectors = data["vectors"]
        texts = data["texts"].tolist()
        raw_meta = data["meta"].tolist() if "meta" in data.files else [{}] * len(texts)
        meta = [dict(m) for m in raw_meta]
        model_name = str(data["model_name"].item()) if "model_name" in data.files else ""
        return cls(vectors=vectors, texts=texts, meta=meta, model_name=model_name)

    @staticmethod
    def save(
        path: Path,
        *,
        vectors: np.ndarray,
        texts: list[str],
        meta: list[dict[str, Any]],
        model_name: str,
    ) -> None:
        np.savez_compressed(
            path,
            vectors=vectors.astype(np.float32),
            texts=np.array(texts, dtype=object),
            meta=np.array(meta, dtype=object),
            model_name=np.array(model_name),
        )

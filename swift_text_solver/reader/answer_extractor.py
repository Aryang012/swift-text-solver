from __future__ import annotations

import re

import numpy as np

from swift_text_solver.indexer.embedder import Embedder

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _split_sentences(passage: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(passage) if p.strip()]
    return parts or ([passage.strip()] if passage.strip() else [])


def extract_answer(
    query: str,
    contexts: list[str],
    *,
    embedder: Embedder,
    max_sentences: int = 3,
) -> str:
    """Pick the most query-relevant sentences from retrieved passages (extractive)."""
    sentences: list[str] = []
    for ctx in contexts:
        sentences.extend(_split_sentences(ctx))
    if not sentences:
        return ""
    uniq: list[str] = []
    seen: set[str] = set()
    for s in sentences:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    if not uniq:
        return ""
    q = embedder.encode([query])[0]
    s_emb = embedder.encode(uniq)
    scores = s_emb @ q.astype(np.float32)
    order = np.argsort(-scores)[: max(1, max_sentences)]
    picked = [uniq[int(i)] for i in order]
    return " ".join(picked)

"""Layer 2: meaning similarity between the bot answer and the reference answer.

Uses sentence-transformers when installed and EMBEDDINGS=st (needs a model download);
otherwise TF-IDF cosine, which needs nothing and is good enough for a demo.
"""
from __future__ import annotations

import os
from functools import lru_cache

from ..text import cosine


@lru_cache(maxsize=1)
def _st_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2"))


def semantic_similarity(answer: str, reference: str) -> float:
    if not answer:
        return 0.0
    if os.getenv("EMBEDDINGS") == "st":
        from sentence_transformers import util

        emb = _st_model().encode([answer, reference], normalize_embeddings=True)
        return float(util.cos_sim(emb[0], emb[1]))
    return cosine(answer, reference)

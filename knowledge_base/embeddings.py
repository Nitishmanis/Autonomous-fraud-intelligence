"""Sentence Transformer embeddings with deterministic offline hash fallback for ChromaDB."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import Any

import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class DeterministicHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Offline-safe 384-d signed feature-hashing + n-gram embedding for ChromaDB."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def name(self) -> str:
        return f"deterministic_hash_{self.dim}"

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        # Unigrams + bigrams for semantic phrase sensitivity offline
        grams = list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 8) & 1) else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        return [self._embed_one(doc) for doc in input]


class SentenceTransformerEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB EmbeddingFunction backed by SentenceTransformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, local_files_only=False)

    def name(self) -> str:
        return f"sentence_transformer_{self.model_name}"

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        embeddings = self._model.encode(list(input), normalize_embeddings=True)
        return [row.tolist() for row in embeddings]


def get_embedding_function(
    model_name: str = "all-MiniLM-L6-v2",
    prefer_offline_hash: bool | None = None,
) -> EmbeddingFunction[Documents]:
    """Return SentenceTransformer embedder, falling back cleanly when offline or configured."""
    if prefer_offline_hash is None:
        prefer_offline_hash = os.getenv("EMBEDDING_MODE", "").lower() == "hash"

    if prefer_offline_hash:
        return DeterministicHashEmbeddingFunction()

    try:
        return SentenceTransformerEmbeddingFunction(model_name=model_name)
    except Exception as exc:
        logger.warning(
            "SentenceTransformer '%s' unavailable (%s); using deterministic hash embedder.",
            model_name,
            exc,
        )
        return DeterministicHashEmbeddingFunction()

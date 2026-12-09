"""Embedding services using Sentence Transformers (with deterministic test fallback)."""

import hashlib
import logging
import math
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class EmbeddingService(Protocol):
    """Protocol for text embedding providers."""

    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbeddingService:
    """Lazy-loaded Sentence Transformers embedding service."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._dimension: int | None = None

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            self._dimension = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dimension(self) -> int:
        model = self._load_model()
        if self._dimension is None:
            self._dimension = int(model.get_sentence_embedding_dimension())
        return self._dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load_model()
        vectors = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


class HashEmbeddingService:
    """Lightweight deterministic n-gram hash embedder for offline unit tests."""

    def __init__(self, dimension: int = 128) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimension
        tokens = [tok.strip(".,:;()[]{}\"'").lower() for tok in text.split()]
        tokens = [t for t in tokens if t]
        for tok in tokens:
            # Add word and character trigram hashes for fuzzy lexical overlap
            grams = [tok] + [tok[i : i + 3] for i in range(max(0, len(tok) - 2))]
            for g in grams:
                digest = hashlib.sha256(g.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self._dimension
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

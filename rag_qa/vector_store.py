"""A tiny in-memory vector store with a FAISS-style API.

FAISS exposes ``add`` / ``search`` over dense vectors; this class mirrors
that shape over sparse TF-IDF dicts so the rest of the pipeline does not
change when you move to real FAISS + neural embeddings in production.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .embeddings import TfidfEmbedder


@dataclass
class SearchResult:
    """One retrieved chunk with its similarity score."""

    chunk_id: int
    text: str
    source: str
    score: float


@dataclass
class VectorStore:
    """Stores chunk texts, their vectors, and where they came from."""

    _vectors: list[dict[str, float]] = field(default_factory=list)
    _texts: list[str] = field(default_factory=list)
    _sources: list[str] = field(default_factory=list)

    def add(self, vectors: list[dict[str, float]], texts: list[str], source: str) -> list[int]:
        """Add *vectors* (with their raw *texts*) under one *source* name.

        Returns the integer ids assigned to the new entries, mirroring how
        FAISS reports the ids of added vectors.
        """
        if len(vectors) != len(texts):
            raise ValueError("vectors and texts must have the same length")
        ids: list[int] = []
        for vector, text in zip(vectors, texts):
            ids.append(len(self._texts))
            self._vectors.append(vector)
            self._texts.append(text)
            self._sources.append(source)
        return ids

    def search(self, query_vector: dict[str, float], k: int = 3) -> list[SearchResult]:
        """Return the top-*k* chunks most similar to *query_vector*."""
        if k <= 0 or not self._vectors:
            return []
        scored = [
            SearchResult(
                chunk_id=i,
                text=self._texts[i],
                source=self._sources[i],
                score=TfidfEmbedder.cosine(query_vector, vector),
            )
            for i, vector in enumerate(self._vectors)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def __len__(self) -> int:
        return len(self._texts)

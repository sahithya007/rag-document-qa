"""Text chunking for RAG ingestion.

Splits raw document text into overlapping, word-based chunks that are small
enough to retrieve precisely but large enough to keep their meaning.
"""

from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 30) -> list[str]:
    """Split *text* into chunks of at most ``chunk_size`` words.

    Consecutive chunks share ``overlap`` words so a fact that straddles a
    chunk boundary is still fully contained in at least one chunk.

    Args:
        text: The raw document text.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of words repeated from the previous chunk.

    Returns:
        A list of chunk strings (empty when the input has no words).
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks

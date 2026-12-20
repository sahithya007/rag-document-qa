"""TF-IDF embeddings — a dependency-free stand-in for neural embeddings.

Each chunk becomes a sparse vector (dict of term -> weight) where a term's
weight is tf * idf: frequent in this chunk, rare across the whole corpus.
Cosine similarity over these vectors is a solid lexical retriever and makes
the whole pipeline runnable offline with the standard library only.

In production this module is the one to swap: replace ``TfidfEmbedder``
with a sentence-transformer / API embedding model and keep the same
``fit`` / ``embed`` interface.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_WORD_RE = re.compile(r"[a-z0-9]+")

# Small English stopword list: keeps vectors focused on content words.
STOPWORDS = frozenset(
    "a an the is are was were be been being of to in on for with as at by "
    "from or and not no it its this that these those i you he she we they "
    "do does did have has had can could will would shall should may might "
    "what when where who whom how why which".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase *text* and return content tokens (stopwords removed)."""
    return [tok for tok in _WORD_RE.findall(text.lower()) if tok not in STOPWORDS]


class TfidfEmbedder:
    """Fit a TF-IDF model on a corpus and embed texts as sparse vectors."""

    def __init__(self) -> None:
        self._idf: dict[str, float] = {}
        self._fitted = False

    def fit(self, documents: list[str]) -> "TfidfEmbedder":
        """Learn inverse document frequencies from *documents*."""
        n = len(documents)
        doc_freq: Counter[str] = Counter()
        for doc in documents:
            for term in set(tokenize(doc)):
                doc_freq[term] += 1
        # Smoothed idf, always >= a small positive floor.
        self._idf = {
            term: math.log((n + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()
        }
        self._fitted = True
        return self

    def embed(self, text: str) -> dict[str, float]:
        """Return the L2-normalised TF-IDF vector for *text* as a dict."""
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must be fitted before embed()")
        counts = Counter(tokenize(text))
        if not counts:
            return {}
        total = sum(counts.values())
        vector = {
            term: (count / total) * self._idf[term]
            for term, count in counts.items()
            if term in self._idf
        }
        norm = math.sqrt(sum(w * w for w in vector.values()))
        if norm == 0.0:
            return {}
        return {term: w / norm for term, w in vector.items()}

    @staticmethod
    def cosine(a: dict[str, float], b: dict[str, float]) -> float:
        """Cosine similarity of two sparse vectors (0.0 when disjoint)."""
        if not a or not b:
            return 0.0
        # Iterate over the smaller vector.
        if len(a) > len(b):
            a, b = b, a
        return sum(weight * b.get(term, 0.0) for term, weight in a.items())

"""DocumentQA — retrieval plus answer composition.

Two answer modes:

* **Extractive (default, fully offline):** picks the sentences from the
  retrieved chunks that overlap the question most, and returns them with
  citations like ``[1]`` pointing at the source chunks. No API key, no
  network — the answer is guaranteed to be grounded in the document.
* **Claude (optional):** when ``ANTHROPIC_API_KEY`` is set in the
  environment and the ``anthropic`` package is installed, the retrieved
  chunks are sent to Claude, which writes a natural-language answer. The
  extractive path remains the fallback if anything goes wrong.
"""

from __future__ import annotations

import os
import re

from .chunker import chunk_text
from .embeddings import TfidfEmbedder, tokenize
from .vector_store import SearchResult, VectorStore

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


class DocumentQA:
    """Ingest documents and answer questions about them."""

    def __init__(self, chunk_size: int = 120, overlap: int = 30) -> None:
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._embedder = TfidfEmbedder()
        self._store = VectorStore()
        self._pending: list[tuple[str, str]] = []  # (text, source) awaiting fit
        self._ready = False

    # ------------------------------------------------------------------ ingest
    def ingest_text(self, text: str, source: str = "document") -> int:
        """Chunk and index *text*. Returns the number of chunks added.

        The embedder is (re)fitted over everything ingested so far, then all
        chunks are re-embedded — simple and correct for portfolio-scale
        corpora (a production system would use incremental indexing).
        """
        chunks = chunk_text(text, self._chunk_size, self._overlap)
        if not chunks:
            return 0
        self._pending.extend((chunk, source) for chunk in chunks)
        all_texts = [chunk for chunk, _ in self._pending]
        self._embedder.fit(all_texts)
        self._store = VectorStore()
        for chunk, src in self._pending:
            self._store.add([self._embedder.embed(chunk)], [chunk], src)
        self._ready = True
        return len(chunks)

    def ingest_file(self, path: str) -> int:
        """Read a .txt/.md file and ingest it. Returns chunks added."""
        with open(path, encoding="utf-8") as fh:
            return self.ingest_text(fh.read(), source=os.path.basename(path))

    # --------------------------------------------------------------- retrieval
    def retrieve(self, question: str, k: int = 3) -> list[SearchResult]:
        """Return the top-*k* chunks relevant to *question*."""
        if not self._ready:
            return []
        return self._store.search(self._embedder.embed(question), k=k)

    # ----------------------------------------------------------------- answer
    def answer(self, question: str, k: int = 3) -> str:
        """Answer *question*, citing the chunks used as ``[n]``."""
        results = [r for r in self.retrieve(question, k=k) if r.score > 0.0]
        if not results:
            return "I could not find anything about that in the ingested documents."

        claude_answer = self._try_claude(question, results)
        if claude_answer:
            return claude_answer + "\n\n" + self._citations(results)
        return self._extractive_answer(question, results)

    def _extractive_answer(self, question: str, results: list[SearchResult]) -> str:
        """Compose an answer from the best-matching sentences, with citations."""
        question_terms = set(tokenize(question))
        ranked: list[tuple[float, str, int]] = []  # (overlap, sentence, citation no.)
        for citation_no, result in enumerate(results, start=1):
            sentences = _SENTENCE_RE.findall(result.text) or [result.text]
            for sentence in sentences:
                sentence = " ".join(sentence.split())
                if not sentence:
                    continue
                overlap = len(question_terms & set(tokenize(sentence)))
                ranked.append((overlap, sentence, citation_no))
        if not ranked:
            return "I could not find anything about that in the ingested documents."

        ranked.sort(key=lambda item: (-item[0], item[2]))
        picked: list[tuple[str, int]] = []
        seen: set[str] = set()
        for _, sentence, citation_no in ranked:
            if sentence not in seen:
                picked.append((sentence, citation_no))
                seen.add(sentence)
            if len(picked) == 3:
                break

        lines = [" ".join(f"{s} [{n}]" for s, n in picked), "", self._citations(results)]
        return "\n".join(lines)

    @staticmethod
    def _citations(results: list[SearchResult]) -> str:
        lines = ["Sources:"]
        for i, r in enumerate(results, start=1):
            preview = " ".join(r.text.split())[:110]
            lines.append(f"  [{i}] {r.source} (chunk {r.chunk_id}, score {r.score:.3f}) — {preview}...")
        return "\n".join(lines)

    # ------------------------------------------------------------------ Claude
    def _try_claude(self, question: str, results: list[SearchResult]) -> str | None:
        """Optional Claude generation; returns None to fall back to extractive."""
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return None
        try:
            import anthropic  # type: ignore[import-not-found]
        except ImportError:
            return None
        context = "\n\n".join(
            f"[{i}] {r.text}" for i, r in enumerate(results, start=1)
        )
        prompt = (
            "Answer the question using ONLY the context below. Cite the chunks "
            "you use with [n] markers. If the context does not contain the "
            f"answer, say so.\n\nContext:\n{context}\n\nQuestion: {question}"
        )
        try:
            client = anthropic.Anthropic()
            message = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=512,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(
                block.text for block in message.content if block.type == "text"
            ).strip() or None
        except Exception:
            return None

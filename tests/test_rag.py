"""Unit tests for rag_qa — standard-library unittest only.

Run from the project root:  python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rag_qa import DocumentQA, TfidfEmbedder, VectorStore, chunk_text  # noqa: E402
from rag_qa.embeddings import tokenize  # noqa: E402


class TestChunker(unittest.TestCase):
    def test_chunks_respect_size_and_overlap(self):
        text = " ".join(f"word{i}" for i in range(100))
        chunks = chunk_text(text, chunk_size=40, overlap=10)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.split()), 40)
        # Overlap: the last word of chunk 1 reappears in chunk 2.
        self.assertIn(chunks[0].split()[-1], chunks[1].split())

    def test_empty_text_gives_no_chunks(self):
        self.assertEqual(chunk_text("   "), [])

    def test_short_text_single_chunk(self):
        self.assertEqual(chunk_text("hello world"), ["hello world"])

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("a b c", chunk_size=5, overlap=5)


class TestEmbeddings(unittest.TestCase):
    def test_tokenize_removes_stopwords_and_case(self):
        self.assertEqual(tokenize("The Cat and the DOG"), ["cat", "dog"])

    def test_identical_texts_have_cosine_one(self):
        embedder = TfidfEmbedder().fit(["python data pipelines", "java spring services"])
        vec = embedder.embed("python data pipelines")
        self.assertAlmostEqual(TfidfEmbedder.cosine(vec, vec), 1.0, places=6)

    def test_disjoint_texts_have_cosine_zero(self):
        embedder = TfidfEmbedder().fit(["python data", "java spring"])
        self.assertEqual(
            TfidfEmbedder.cosine(embedder.embed("python"), embedder.embed("java")),
            0.0,
        )

    def test_embed_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            TfidfEmbedder().embed("anything")


class TestVectorStore(unittest.TestCase):
    def test_search_ranks_relevant_chunk_first(self):
        docs = [
            "employees receive 24 days of annual leave every year",
            "salaries are paid on the last working day of the month",
            "the daily meal allowance for travel is 1500 rupees",
        ]
        embedder = TfidfEmbedder().fit(docs)
        store = VectorStore()
        store.add([embedder.embed(d) for d in docs], docs, source="handbook")
        results = store.search(embedder.embed("how many days of annual leave"), k=1)
        self.assertEqual(len(results), 1)
        self.assertIn("24 days", results[0].text)
        self.assertGreater(results[0].score, 0.0)


class TestDocumentQA(unittest.TestCase):
    DOC = (
        "NovaPay employees receive 24 days of paid annual leave per year. "
        "Sick leave is 12 days per year. Salaries are paid on the last working "
        "day of every month. The probation period is three months for all roles."
    )

    def setUp(self):
        self.qa = DocumentQA(chunk_size=60, overlap=10)
        self.qa.ingest_text(self.DOC, source="test-doc")

    def test_answer_mentions_retrieved_fact(self):
        answer = self.qa.answer("How many days of annual leave do employees receive?")
        self.assertIn("24 days", answer)

    def test_answer_includes_citations(self):
        answer = self.qa.answer("When are salaries paid?")
        self.assertIn("Sources:", answer)
        self.assertIn("[1]", answer)

    def test_unrelated_question_reports_no_match(self):
        answer = self.qa.answer("What is the airspeed of a swallow?")
        self.assertIn("could not find", answer)


if __name__ == "__main__":
    unittest.main()

"""rag_qa — a small, dependency-free Retrieval-Augmented Generation (RAG)
document question-answering package.

Pipeline: chunk -> embed (TF-IDF) -> store/search (cosine similarity)
-> retrieve -> compose an answer with source citations.
"""

from .chunker import chunk_text
from .embeddings import TfidfEmbedder, tokenize
from .vector_store import VectorStore
from .qa import DocumentQA

__all__ = ["chunk_text", "TfidfEmbedder", "tokenize", "VectorStore", "DocumentQA"]
__version__ = "1.0.0"

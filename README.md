# RAG Document Q&A Assistant

Ask questions about your own documents and get answers **with citations** —
built from scratch in pure Python.

Upload a document, ask *"How many days of annual leave do employees get?"*,
and the system retrieves the exact passages that answer you and quotes them
back with source references. No hallucinated answers: every response is
grounded in text that actually exists in the document.

## The problem

Company handbooks, policy PDFs, project docs and manuals are full of answers
nobody can find quickly. Keyword search makes you read the whole document;
a plain chatbot will happily invent an answer. **Retrieval-Augmented
Generation (RAG)** fixes both: it first *retrieves* the relevant passages
from your documents, then *generates* an answer using only those passages —
with citations so you can verify it.

## How it works

```
                ┌──────────── INGESTION ────────────┐
  .txt / .md ──►  chunker.py ──► embeddings.py ──► vector_store.py
  document        split into      TF-IDF sparse      FAISS-style
                  overlapping     vectors            add() / search()
                  word chunks
                └───────────────────────────────────┘
                              │
  question ──► TF-IDF embed ──► search top-k chunks ──► qa.py
                                                          │
                                    ┌─────────────────────┴───────────────┐
                                    │  extractive composer (default,    │
                                    │  offline, stdlib only)            │
                                    │          — or —                   │
                                    │  Claude generation (optional,     │
                                    │  ANTHROPIC_API_KEY)               │
                                    └─────────────────────┬─────────────┘
                                                          ▼
                                          answer + [n] citations
```

| File | What it does |
|---|---|
| `rag_qa/chunker.py` | Splits text into overlapping word chunks (default 120 words, 30 overlap) so facts near a boundary survive in a neighbouring chunk |
| `rag_qa/embeddings.py` | TF-IDF embeddings with stopword filtering, L2 normalisation and cosine similarity — a dependency-free stand-in for neural embeddings |
| `rag_qa/vector_store.py` | In-memory vector store with a FAISS-style `add` / `search` API returning scored results |
| `rag_qa/qa.py` | The pipeline: ingest → retrieve top-k → compose. Extractive mode picks the best-matching sentences from the retrieved chunks and cites them; Claude mode (optional) writes a natural answer from the same chunks |
| `app.py` | CLI — single-question mode or an interactive Q&A loop |

## Run it

**Nothing to install** — the core uses only the Python 3 standard library.

```bash
# Single question
python app.py sample_data/novapay_handbook.txt "How many days of annual leave do employees get?"

# Interactive mode — ingest once, keep asking
python app.py sample_data/novapay_handbook.txt

# Run the tests
python -m unittest discover -s tests -v
```

Bring your own document: any `.txt` or `.md` file works the same way.

### Sample output (real run)

```
$ python app.py sample_data/novapay_handbook.txt "How many days of annual leave do employees get?"
Ingested sample_data/novapay_handbook.txt: 6 chunks indexed.

Each employee receives 24 days of paid annual leave per year, plus 12 days
of sick leave. [1] Annual leave must be requested at least five working days
in advance through the HR portal. [1] Unused annual leave can be carried
forward up to a maximum of 10 days into the next calendar year. [1]

Sources:
  [1] novapay_handbook.txt (chunk 1, score 0.465) — ...
  [2] novapay_handbook.txt (chunk 0, score 0.373) — ...
  [3] novapay_handbook.txt (chunk 2, score 0.118) — ...
```

```
$ python app.py sample_data/novapay_handbook.txt "What is the daily meal allowance for domestic travel?"
The daily meal allowance for domestic travel is 1500 rupees per day. [1] ...
```

Ask something the document doesn't cover and it says so instead of guessing:

```
I could not find anything about that in the ingested documents.
```

### Optional: Claude-generated answers

```bash
pip install anthropic
export ANTHROPIC_API_KEY="your-key"
python app.py your_document.txt "your question"
```

With a key present, the retrieved chunks are sent to Claude, which writes a
fluent answer — still grounded in, and citing, the same retrieved chunks.
Without a key (or if the call fails) it falls back to extractive mode, so
the tool **always works offline**.

## Tech stack

- **Python 3** (standard library only for the core)
- Concepts: chunking strategies, TF-IDF, cosine similarity, vector search,
  retrieval grounding, citation-based answers
- Optional: **Claude API** (`anthropic`), with **LangChain / FAISS /
  FastAPI** as the production path (below)

## Tests

12 unit tests covering the chunker, TF-IDF/cosine maths, vector-store
ranking, and end-to-end Q&A — all passing:

```bash
python -m unittest discover -s tests -v
```

## Production roadmap

The dependency-free components are deliberately swappable, one at a time:

1. **Real embeddings** — replace `TfidfEmbedder` with
   `sentence-transformers` (or a hosted embedding model) behind the same
   `fit` / `embed` interface for semantic (not just lexical) retrieval.
2. **FAISS** — replace `VectorStore` with `faiss-cpu` for million-chunk
   scale and persisted indexes.
3. **LangChain** — adopt LangChain loaders/splitters for PDF, DOCX and web
   ingestion, and its retriever/chain abstractions.
4. **FastAPI service** — expose `POST /ingest` and `POST /ask` endpoints
   around `DocumentQA`, served with uvicorn; add a small Streamlit or web
   front end.
5. **Claude generation by default** — keep extractive mode as the offline
   fallback and for regression-testing retrieval quality.
6. **Evaluation** — add a golden Q&A set and measure retrieval recall@k and
   answer faithfulness before/after each swap above.

## Project structure

```
rag-document-qa/
├── app.py                     # CLI (single question or interactive loop)
├── rag_qa/
│   ├── __init__.py
│   ├── chunker.py             # overlapping word chunking
│   ├── embeddings.py          # TF-IDF embeddings + cosine similarity
│   ├── vector_store.py        # FAISS-style add/search vector store
│   └── qa.py                  # ingest / retrieve / answer (+ optional Claude)
├── sample_data/
│   └── novapay_handbook.txt   # fictional company handbook to try it on
├── tests/
│   └── test_rag.py            # 12 unittest tests
└── requirements.txt           # core: stdlib only; production deps as notes
```

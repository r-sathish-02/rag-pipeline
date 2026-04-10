# RAG Pipeline

A production-ready Retrieval-Augmented Generation (RAG) pipeline built on LangChain, LangGraph, ChromaDB, and Groq. The system ingests documents (PDF, CSV, TXT, DOCX), converts them into dense vector embeddings, and answers natural-language queries by retrieving the most relevant context before passing it to an LLM — rather than relying solely on the model's parametric knowledge.

> **Stack:** LangChain · LangGraph · Marker (PDF) · ChromaDB · SentenceTransformers · CrossEncoder · Groq (Llama 3.3 70B)

---

## How it works

The pipeline operates in two distinct phases:

**Phase 1 — Indexing**

Documents are loaded and parsed by format-specific loaders, then split into overlapping 500-character chunks by `RecursiveCharacterTextSplitter`. Each chunk is encoded into a 384-dimensional dense vector using the `all-MiniLM-L6-v2` bi-encoder. Vectors are stored persistently in a local ChromaDB collection using cosine distance.

**Phase 2 — Querying**

The user's query is embedded with the same bi-encoder. ChromaDB performs an approximate nearest-neighbour search and returns the top 10 candidate chunks. A CrossEncoder (`ms-marco-MiniLM-L-6-v2`) then re-scores all 10 candidates with full query-document attention — a significantly more precise relevance signal than cosine similarity — and the top 3 are selected.

A LangGraph workflow then classifies the query: if the top CrossEncoder score exceeds `DOC_RELEVANCE_THRESHOLD`, the retrieved chunks are injected into the LLM prompt as context. If not, the LLM answers as a general assistant without any document context. This prevents the model from hallucinating document-based answers when the query is unrelated to indexed content.

All Q&A pairs are persisted to a dated JSON file under `qa_history/`.

---

## Project structure

```
rag_project/
├── main.py                        ← CLI entry point (index / ask / history / info / clear)
├── config.py                      ← All settings, paths, and env var loading
├── pyproject.toml                 ← Project metadata and uv dependencies
├── uv.lock                        ← Locked dependency tree
├── .env.example                   ← Environment variable template
├── data/                          ← Drop source files here before indexing
├── chroma_db/                     ← Persistent vector store (auto-created on first run)
├── logs/                          ← Daily rotating log files (auto-created)
├── qa_history/                    ← Per-day Q&A JSON history (auto-created)
└── src/
    ├── loader/document_loader.py  ← Multi-format loader: PDF (Marker), CSV, TXT, DOCX
    ├── logger/log_setup.py        ← LoggerFactory with daily file rotation
    ├── chunker/text_chunker.py    ← RecursiveCharacterTextSplitter wrapper
    ├── embedder/embedder.py       ← HuggingFace sentence-transformers (singleton)
    ├── vectorstore/chroma_store.py← ChromaDB persistent store via LangChain
    ├── reranker/reranker.py       ← CrossEncoder re-ranker
    ├── retriever/retriever.py     ← Two-stage retrieval: vector search → re-rank
    ├── graph/rag_graph.py         ← LangGraph RAG workflow with conditional routing
    └── qa/qa_engine.py            ← Orchestrates ask(), history, and JSON persistence
```

---

## Requirements

- Python 3.11+
- [`uv`](https://github.com/astral-sh/uv) (recommended) or `pip`
- A [Groq API key](https://console.groq.com/) (free tier available)

---

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd rag_project
```

### 2. Install dependencies

Using `uv` (recommended — significantly faster than pip):

```bash
uv sync
```

Or with pip into a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e .
```

### 3. Configure environment variables

Copy the example file and fill in your values:

```bash
cp .env.example .env
```

Open `.env` and set:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_MODEL_NAME=llama-3.3-70b-versatile
LLM_TEMPERATURE=0.2
DOC_RELEVANCE_THRESHOLD=-11.0
```

`DOC_RELEVANCE_THRESHOLD` controls the CrossEncoder score cutoff. Scores above this route to the document-answer branch; scores below fall back to general LLM. The default of `-11.0` is deliberately permissive — tighten it (e.g. `-5.0`) if you want stricter document relevance enforcement.

---

## Usage

### Index documents

```bash
python main.py index --files data/report.pdf data/data.csv data/notes.txt
```

This loads, chunks, embeds, and stores all files into ChromaDB. Safe to re-run — document IDs are deterministic hashes, so duplicates are not inserted.

Override chunk settings at index time:

```bash
python main.py index --files data/report.pdf --chunk-size 800 --chunk-overlap 150
```

### Ask a question

```bash
python main.py ask --query "What is the main finding?"
```

Output includes the answer, the routing decision (document vs general), the CrossEncoder top score, and the source chunks with file name, page number, and re-rank score.

Skip re-ranking (faster, slightly less precise):

```bash
python main.py ask --query "Summarise the key points" --no-rerank
```

### View Q&A history

```bash
python main.py history           # all of today's entries
python main.py history --last-n 5
```

### Inspect the vector store

```bash
python main.py info
```

### Clear the vector store

```bash
python main.py clear             # prompts for confirmation
```

---

## Python API

The pipeline can be used directly without the CLI:

```python
from src.loader.document_loader import DocumentLoader
from src.chunker.text_chunker import TextChunker
from src.vectorstore.chroma_store import VectorStore
from src.reranker.reranker import Reranker
from src.retriever.retriever import Retriever
from src.qa.qa_engine import QAEngine

# Assemble pipeline
vector_store = VectorStore()
retriever    = Retriever(vector_store, Reranker())
engine       = QAEngine(retriever)

# Index
loader  = DocumentLoader()
chunker = TextChunker()
docs    = loader.load("data/report.pdf")
chunks  = chunker.split(docs)
vector_store.add_documents(chunks)

# Query
engine.ask("What is this report about?")
```

---

## Configuration reference

All parameters live in `config.py` and can be overridden via environment variables or by editing the file directly.

| Parameter | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `500` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `100` | Character overlap between consecutive chunks |
| `INITIAL_K` | `10` | Candidate chunks fetched from ChromaDB |
| `FINAL_K` | `3` | Chunks returned after CrossEncoder re-ranking |
| `EMBED_MODEL_NAME` | `all-MiniLM-L6-v2` | Bi-encoder for indexing and query embedding |
| `RERANK_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | CrossEncoder for re-ranking |
| `EMBED_DEVICE` | `cpu` | Set to `cuda` for GPU acceleration |
| `CHROMA_DISTANCE` | `cosine` | Distance metric for ChromaDB collection |
| `DOC_RELEVANCE_THRESHOLD` | `-11.0` | CrossEncoder score cutoff for routing |
| `GROQ_MODEL_NAME` | `llama-3.3-70b-versatile` | Groq model used for generation |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature for the LLM |

---

## Supported file types

| Extension | Parser | Notes |
|---|---|---|
| `.pdf` | [Marker](https://github.com/VikParuchuri/marker) | Converts to markdown before chunking — preserves headings and tables |
| `.csv` | LangChain `CSVLoader` | Each row becomes an individual document |
| `.txt` | LangChain `TextLoader` | Auto-detects encoding (utf-8, utf-16, latin-1) |
| `.docx` | LangChain `Docx2txtLoader` | Entire document treated as a single document |

---

## Logs

Logs are written to `logs/` with daily rotation. Log level defaults to `INFO`. To change it, set `LOG_LEVEL` in `config.py`.

```
logs/
└── rag_2026-04-11.log
```

---

## Notes

- The first time a PDF is indexed, Marker will download its ML models (~500MB). Subsequent runs use the cached models.
- ChromaDB persists to `chroma_db/` on disk — the vector store survives restarts without re-indexing.
- The embedder and CrossEncoder are both lazy-loaded on first use to avoid startup overhead when running non-inference commands like `info` or `history`.

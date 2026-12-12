<<<<<<< HEAD
# Advanced RAG PDF Assistant (PRO-RAG)

A modular document question-answering system combining multiple retrieval and
context-improvement techniques, with a professional Streamlit frontend built on
top of the existing backend.

## Features

Backend retrieval pipeline:

- PDF and TXT ingestion and chunking
- ChromaDB vector search with metadata and score tracking
- Multi-Query Retrieval
- Step-Back Prompting
- Query Decomposition
- HyDE (Hypothetical Document Embeddings)
- Hybrid Retrieval (Chroma semantic search + BM25 keyword search)
- Reciprocal Rank Fusion (RRF)
- LLM-based reranking
- LLM-based contextual compression
- Grounded answers with verified source/page/chunk citations
- Metadata filtering
- Retrieval evaluation with Precision@K, Recall@K, MRR, page hits, and
  context relevance

Streamlit frontend:

- **Chat**: grounded answers with real citations, session history, and an
  optional retrieval inspector
- **Documents**: live index inventory, incremental PDF/TXT ingestion, duplicate
  prevention, and index rebuild
- **Retrieval Analytics**: live index metrics plus actual session retrieval
  metrics (latency, retrieved counts, normalized top scores)
- **Evaluation**: runs the real `compare_retrievers` evaluation against the
  dataset and live index, with progress, strategy comparison, failed-case
  diagnostics, and a downloadable Markdown report
- **Settings**: provider/model/embedding details, API-key status (never the key
  value), Top-K, inspector visibility, and validated metadata filters

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your Groq API key.
4. Put your PDF at `documents/sample.pdf` (additional PDF/TXT files can be
   placed under `documents/` or uploaded from the Documents page).

## Run the Streamlit frontend

```bash
streamlit run frontend/streamlit_app.py
```

The app uses one cached `AdvancedRAG` instance. Changing Top-K in Settings is
passed to each `ask()` call and does not rebuild the index. Uploaded files are
stored in `documents/uploads/` and indexed incrementally by the backend.

The dark theme and navigation configuration live in `.streamlit/config.toml`.

## Run the CLI

```bash
python main.py
```

## Rebuilding the index

You can rebuild from the Documents page (with explicit confirmation) or by
constructing the backend with `rebuild_index=True`.

The rebuild deletes and recreates the configured ChromaDB collection and
re-indexes every supported file under `documents/` (including uploads).
Unchanged chunks keep their existing Chroma chunk IDs where possible, so
evaluation ground-truth IDs remain valid.

**Warning:** rebuilding deletes the configured ChromaDB collection before
re-indexing.

## Tests

```bash
python -m unittest discover -s tests -t . -p "test_retrieval.py" -v
python -m unittest discover -s tests -t . -p "test_frontend.py" -v
```

The frontend tests use Streamlit's `AppTest` harness and exercise every page.
`AppTest` prints a harmless "missing ScriptRunContext" warning in bare mode.

## Project layout

```
frontend/
  streamlit_app.py          # entrypoint + st.navigation
  views/                    # page render functions (chat, documents, analytics, evaluation, settings)
  components/               # sidebar, citations, retrieval inspector, metrics, shared UI
  services/rag_service.py   # thin service layer over the existing backend
  utils/                    # session-state and formatting helpers
  assets/                   # logo and favicon
.streamlit/config.toml      # dark theme + navigation/toolbar options
```

`frontend/views/` is intentionally not named `frontend/pages/`: Streamlit treats
a `pages/` directory next to the entrypoint as a legacy multipage app and
bypasses the entrypoint script. Using `views/` with `st.navigation` avoids that
behavior.

## Important notes

- BM25 is rebuilt in memory from the documents stored in ChromaDB each time
  the application starts, and refreshed after ingestion or rebuild.
- HyDE embeds a hypothetical passage to search the vector database; the
  hypothetical passage is never treated as factual answer context.
- Reranking and compression use LLM calls, so they increase latency and API
  usage.
- The LLM is instructed to rank and extract only from retrieved source text,
  but outputs should still be evaluated against a representative test set.
- The included RRF deduplicates repeated documents within each individual
  ranked list and identifies chunks using source, page, and content.
- The backend does not stream tokens, so the frontend shows a `st.status`
  progress box and the final answer; it does not fake streaming.
- The backend has no per-document delete operation. The Documents page explains
  how to remove a document by deleting its file and rebuilding.
- Analytics are session-local (`st.session_state`) and reset when the browser
  session ends; retrieval history is not persisted.
- ChromaDB is configured with the L2 distance metric. Raw vector distances are
  not percentages; the UI shows both raw values and a separate normalized 0-1
  relevance score derived by the backend.
=======
# Advanced-RAG-System
>>>>>>> 5bb5923e07e96be8f28d9d3b471bf11037a501b9

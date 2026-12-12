"""Service layer connecting the Streamlit UI to the existing PRO-RAG backend.

The service layer is intentionally thin: it loads configuration, manages one
cached ``AdvancedRAG`` instance, performs file ingestion through the backend's
own indexing helpers, and calls the existing evaluation module. It never
fabricates retrieval results, scores, citations, or evaluation metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional

from dotenv import load_dotenv
import streamlit as st


# Project paths (backend lives at repository root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = PROJECT_ROOT / "documents"
UPLOADS_DIR = DOCUMENTS_DIR / "uploads"
DB_PATH = PROJECT_ROOT / "chroma_db"
DEFAULT_COLLECTION = "advanced_rag"
DEFAULT_PDF = DOCUMENTS_DIR / "sample.pdf"
DATASET_PATH = PROJECT_ROOT / "tests" / "evaluation" / "dataset.json"
ASSETS_DIR = PROJECT_ROOT / "frontend" / "assets"
LOGO_PATH = ASSETS_DIR / "logo.svg"
FAVICON_PATH = ASSETS_DIR / "favicon.svg"

SUPPORTED_UPLOAD_TYPES = ("pdf", "txt")
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 4


@dataclass
class BackendStatus:
    ok: bool
    message: str
    details: Dict[str, Any]


def load_environment() -> None:
    """Load .env from project root without overriding existing env vars."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def get_config() -> Dict[str, Any]:
    """Return current backend configuration (never includes secrets)."""
    load_environment()
    api_key_set = bool(os.getenv("GROQ_API_KEY", "").strip())
    return {
        "llm_provider": "Groq",
        "llm_model": "openai/gpt-oss-20b",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "vector_db": "ChromaDB",
        "collection_name": DEFAULT_COLLECTION,
        "db_path": str(DB_PATH),
        "documents_dir": str(DOCUMENTS_DIR),
        "uploads_dir": str(UPLOADS_DIR),
        "dataset_path": str(DATASET_PATH),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "retrieval_k": 4,
        "candidate_k": 12,
        "final_k": DEFAULT_TOP_K,
        "api_key_configured": api_key_set,
    }


def _ensure_project_on_path() -> None:
    import sys

    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def build_rag(rebuild_index: bool = False):
    """Create an ``AdvancedRAG`` instance using the existing backend pipeline.

    ``top_k`` is passed per ``ask()`` call, so changing the UI Top-K value does
    not require rebuilding the vector store, BM25 index, or embedding model.
    """
    _ensure_project_on_path()
    load_environment()

    if not os.getenv("GROQ_API_KEY", "").strip():
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Add it to the project .env file "
            "before using chat or evaluation features."
        )

    from rag_pipeline import AdvancedRAG

    return AdvancedRAG(
        pdf_path=DOCUMENTS_DIR if DOCUMENTS_DIR.exists() else DEFAULT_PDF,
        db_path=DB_PATH,
        collection_name=DEFAULT_COLLECTION,
        rebuild_index=rebuild_index,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        final_k=DEFAULT_TOP_K,
    )


@st.cache_resource(show_spinner="Initializing PRO-RAG backend...")
def get_cached_rag():
    """Return the one cached ``AdvancedRAG`` instance for this process."""
    return build_rag(rebuild_index=False)


def clear_rag_cache() -> None:
    """Clear the cached backend resource (used after a full index rebuild)."""
    get_cached_rag.clear()


def check_backend_status(rag: Optional[Any] = None) -> BackendStatus:
    """Check backend readiness without fabricating status."""
    cfg = get_config()
    details: Dict[str, Any] = {
        "api_key_configured": cfg["api_key_configured"],
        "db_path_exists": DB_PATH.exists(),
        "documents_dir_exists": DOCUMENTS_DIR.exists(),
        "uploads_dir_exists": UPLOADS_DIR.exists(),
    }

    if not cfg["api_key_configured"]:
        return BackendStatus(False, "GROQ_API_KEY missing", details)

    if rag is None:
        return BackendStatus(False, "Backend not initialized", details)

    try:
        count = rag.vectorstore._collection.count()
        details["indexed_chunks"] = count
        details["collection"] = getattr(rag, "collection_name", DEFAULT_COLLECTION)
        details["distance_metric"] = getattr(
            getattr(rag, "score_config", None), "distance_metric", "unknown"
        )
        if count <= 0:
            return BackendStatus(False, "Vector store is empty", details)
        return BackendStatus(True, "Connected", details)
    except Exception as exc:
        details["error"] = f"{type(exc).__name__}: {exc}"
        return BackendStatus(False, "Backend check failed", details)


def get_index_stats(rag: Any) -> Dict[str, Any]:
    """Return live index statistics from the existing Chroma collection."""
    stored = rag.vectorstore.get(include=["metadatas"])
    metadatas = stored.get("metadatas") or []
    ids = stored.get("ids") or []

    filenames: List[str] = []
    doc_ids: List[str] = []
    categories: List[str] = []
    pages_by_doc: Dict[str, set] = {}
    chunks_by_doc: Dict[str, int] = {}

    for meta in metadatas:
        meta = meta or {}
        source = str(meta.get("source") or "")
        filename = meta.get("filename") or (Path(source).name if source else None)
        if filename:
            filename = str(filename)
            filenames.append(filename)
            chunks_by_doc[filename] = chunks_by_doc.get(filename, 0) + 1
        doc_id = meta.get("document_id")
        if doc_id:
            doc_ids.append(str(doc_id))
        cat = meta.get("category")
        if cat:
            categories.append(str(cat))
        if filename:
            pages_by_doc.setdefault(filename, set())
            page = meta.get("page_number")
            if page is not None:
                try:
                    pages_by_doc[filename].add(int(page))
                except (TypeError, ValueError):
                    pass

    unique_files = sorted(set(filenames))
    return {
        "total_chunks": len(ids),
        "total_documents": len(unique_files),
        "unique_document_ids": len(set(doc_ids)),
        "filenames": unique_files,
        "categories": sorted(set(categories)),
        "document_ids": sorted(set(doc_ids)),
        "pages_by_document": {k: len(v) for k, v in sorted(pages_by_doc.items())},
        "chunks_by_document": dict(sorted(chunks_by_doc.items())),
        "distance_metric": getattr(
            getattr(rag, "score_config", None), "distance_metric", "unknown"
        ),
    }


def list_indexed_documents(rag: Any) -> List[Dict[str, Any]]:
    """Group indexed chunks into document-level records for the UI."""
    stored = rag.vectorstore.get(include=["metadatas"])
    metadatas = stored.get("metadatas") or []

    docs: Dict[str, Dict[str, Any]] = {}
    for meta in metadatas:
        meta = meta or {}
        source = str(meta.get("source") or "Unknown")
        filename = str(meta.get("filename") or Path(source).name or "Unknown")
        document_id = meta.get("document_id")
        key = str(document_id or filename).lower()
        rec = docs.setdefault(
            key,
            {
                "filename": filename,
                "source": source,
                "document_id": document_id,
                "category": meta.get("category"),
                "chunk_count": 0,
                "pages": set(),
                "created_at": meta.get("created_at"),
            },
        )
        rec["chunk_count"] += 1
        page = meta.get("page_number")
        if page is not None:
            try:
                rec["pages"].add(int(page))
            except (TypeError, ValueError):
                pass
        # Keep the first non-empty metadata values.
        if not rec.get("document_id") and meta.get("document_id"):
            rec["document_id"] = meta.get("document_id")
        if not rec.get("category") and meta.get("category"):
            rec["category"] = meta.get("category")
        if not rec.get("created_at") and meta.get("created_at"):
            rec["created_at"] = meta.get("created_at")

    result = []
    for rec in docs.values():
        pages = sorted(rec["pages"])
        result.append(
            {
                "filename": rec["filename"],
                "source": rec["source"],
                "document_id": rec["document_id"],
                "category": rec["category"],
                "chunk_count": rec["chunk_count"],
                "page_count": len(pages) if pages else None,
                "pages": pages,
                "created_at": rec["created_at"],
            }
        )
    result.sort(key=lambda item: str(item["filename"]).lower())
    return result


def get_filter_options(rag: Any) -> Dict[str, List[Any]]:
    """Return valid filter values from real indexed metadata."""
    stats = get_index_stats(rag)
    docs = list_indexed_documents(rag)
    pages: set = set()
    for doc in docs:
        pages.update(doc.get("pages") or [])
    return {
        "filenames": stats.get("filenames", []),
        "categories": stats.get("categories", []),
        "document_ids": stats.get("document_ids", []),
        "pages": sorted(pages),
    }


def validate_filters(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Validate metadata filters using the backend's own validator."""
    _ensure_project_on_path()
    from retrieval.metadata_filter import validate_metadata_filters

    return validate_metadata_filters(filters)


def ask_question(
    rag: Any,
    question: str,
    *,
    top_k: int = DEFAULT_TOP_K,
    filters: Optional[Dict[str, Any]] = None,
    debug: bool = False,
) -> Dict[str, Any]:
    """Execute the real RAG pipeline and attach UI-friendly timing."""
    start = time.perf_counter()
    result = rag.ask(question, filters=filters, top_k=top_k, debug=debug)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    result["ui_latency_ms"] = round(elapsed_ms, 2)
    return result


def _validate_upload(uploaded_file) -> str:
    name = Path(str(getattr(uploaded_file, "name", ""))).name
    if not name:
        raise ValueError("Uploaded file has no name.")
    suffix = Path(name).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_UPLOAD_TYPES:
        raise ValueError(
            f"Unsupported file type '.{suffix}'. Supported types: "
            f"{', '.join(SUPPORTED_UPLOAD_TYPES)}."
        )
    return name


def save_uploaded_file(uploaded_file) -> Path:
    """Save an uploaded PDF/TXT into ``documents/uploads/``.

    A file with the same name is replaced on disk. Index duplicate prevention
    still happens in the backend by indexed filename/document_id, so re-uploading
    an already indexed file is reported as skipped instead of duplicated.
    """
    name = _validate_upload(uploaded_file)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS_DIR / name
    dest.write_bytes(uploaded_file.getbuffer())
    return dest


def ingest_uploaded_files(
    rag: Any,
    uploaded_files: Iterable[Any],
    *,
    category: Optional[str] = None,
) -> Dict[str, Any]:
    """Save and incrementally index uploaded PDF/TXT files via the backend."""
    if not hasattr(rag, "ingest_files"):
        raise RuntimeError(
            "The loaded backend does not expose ingest_files(); rebuild/restart "
            "the app with the updated backend."
        )

    paths: List[Path] = []
    save_errors: List[Dict[str, str]] = []
    for uploaded in uploaded_files:
        try:
            paths.append(save_uploaded_file(uploaded))
        except Exception as exc:
            save_errors.append(
                {
                    "filename": str(getattr(uploaded, "name", "unknown")),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    if not paths:
        return {
            "added": [],
            "skipped": [],
            "failed": save_errors,
            "total_chunks_added": 0,
            "before_chunk_count": None,
            "after_chunk_count": None,
            "category": category,
        }

    result = rag.ingest_files(paths, category=category or rag.default_category)
    if save_errors:
        result.setdefault("failed", []).extend(save_errors)
    return result


def document_already_indexed(rag: Any, filename: str) -> bool:
    return any(
        str(doc.get("filename", "")).lower() == filename.lower()
        for doc in list_indexed_documents(rag)
    )


def rebuild_index(rag: Any) -> Dict[str, Any]:
    """Rebuild the index in place through the backend's own ingestion path."""
    if hasattr(rag, "rebuild_index"):
        return rag.rebuild_index()
    # Backwards-compatible fallback for older backend snapshots.
    clear_rag_cache()
    return build_rag(rebuild_index=True)


def load_dataset():
    """Load the existing evaluation dataset from disk."""
    _ensure_project_on_path()
    from evaluation.dataset import load_evaluation_dataset

    return load_evaluation_dataset(DATASET_PATH)


def run_evaluation(
    rag: Any,
    k: int = 4,
    include_llm_stages: bool = False,
    progress_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run the real evaluation module and return the structured comparison."""
    _ensure_project_on_path()
    from evaluation.evaluate import compare_retrievers, format_evaluation_report

    cases = load_dataset()
    comparison = compare_retrievers(
        rag,
        cases,
        k=k,
        include_llm_stages=include_llm_stages,
        progress_callback=progress_callback,
    )
    report_md = format_evaluation_report(comparison)
    return {
        "comparison": comparison,
        "report_markdown": report_md,
        "dataset_size": len(cases),
        "dataset_path": str(DATASET_PATH),
        "include_llm_stages": include_llm_stages,
    }

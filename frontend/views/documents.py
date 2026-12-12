"""Documents page for PRO-RAG."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.services.rag_service import (
    SUPPORTED_UPLOAD_TYPES,
    document_already_indexed,
    get_index_stats,
    ingest_uploaded_files,
    list_indexed_documents,
    rebuild_index,
)
from frontend.utils.session_state import get_rag


def _render_flash() -> None:
    ingest_result = st.session_state.pop("last_ingest_result", None)
    if ingest_result:
        added = ingest_result.get("added", [])
        skipped = ingest_result.get("skipped", [])
        failed = ingest_result.get("failed", [])
        if added:
            st.success(
                f"Indexed {len(added)} document(s), adding "
                f"{ingest_result.get('total_chunks_added', 0)} chunk(s). "
                f"Collection now has {ingest_result.get('after_chunk_count')} chunks."
            )
        for item in added:
            st.caption(
                f"Added `{item.get('filename')}` ({item.get('chunks')} chunks, "
                f"category `{item.get('category')}`)."
            )
        for item in skipped:
            st.warning(
                f"Skipped `{item.get('filename')}`: {item.get('reason')}."
            )
        for item in failed:
            st.error(f"Failed `{item.get('filename')}`: {item.get('error')}")

    rebuild_result = st.session_state.pop("last_rebuild_result", None)
    if rebuild_result:
        st.success(
            f"Index rebuilt: {rebuild_result.get('documents')} document(s), "
            f"{rebuild_result.get('chunks')} chunk(s)."
        )


def render() -> None:
    st.title("Documents")
    st.caption(
        "Inspect the live ChromaDB index, incrementally ingest PDF/TXT files, "
        "and rebuild the collection through the backend's own ingestion pipeline."
    )
    _render_flash()

    rag = None
    init_error = None
    try:
        rag = get_rag()
    except Exception as exc:
        init_error = exc
        st.warning(f"Backend is not initialized: {exc}")
        st.info(
            "Document listing requires the existing ChromaDB collection. Fix the "
            "environment and use Reconnect backend in the sidebar."
        )

    if rag is not None:
        try:
            stats = get_index_stats(rag)
            docs = list_indexed_documents(rag)
        except Exception as exc:
            st.error(f"Failed to read index metadata: {exc}")
            docs = []
            stats = {}

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Indexed documents", stats.get("total_documents", 0), border=True)
        c2.metric("Indexed chunks", stats.get("total_chunks", 0), border=True)
        c3.metric("Unique document IDs", stats.get("unique_document_ids", 0), border=True)
        c4.metric("Distance metric", str(stats.get("distance_metric", "unknown")), border=True)

        st.subheader("Indexed documents")
        if not docs:
            st.info("No indexed documents were found in the current ChromaDB collection.")
        else:
            rows = []
            for doc in docs:
                rows.append(
                    {
                        "Filename": doc.get("filename"),
                        "Document ID": doc.get("document_id") or "unavailable",
                        "Category": doc.get("category") or "unavailable",
                        "Chunks": doc.get("chunk_count"),
                        "Pages (indexed)": doc.get("page_count") or "unavailable",
                        "Source path": doc.get("source"),
                        "Created at (metadata)": doc.get("created_at") or "unavailable",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            with st.expander("Page coverage details", expanded=False):
                for doc in docs:
                    pages = doc.get("pages") or []
                    if pages:
                        st.write(
                            f"**{doc.get('filename')}**: pages "
                            f"{', '.join(map(str, pages))}"
                        )
                    else:
                        st.write(
                            f"**{doc.get('filename')}**: page metadata unavailable "
                            "(for example, a text file without page numbers)"
                        )

        st.subheader("Upload and index documents")
        st.caption(
            f"Incremental ingestion supports {', '.join(t.upper() for t in SUPPORTED_UPLOAD_TYPES)}. "
            "Files are saved to `documents/uploads/`, chunked with the backend splitter, "
            "embedded with the configured model, and added to the existing collection. "
            "Duplicate filenames/document IDs are skipped."
        )

        uploader_key = f"document_uploader_{st.session_state.get('uploader_version', 0)}"
        uploaded = st.file_uploader(
            "Upload PDF or TXT files",
            type=list(SUPPORTED_UPLOAD_TYPES),
            accept_multiple_files=True,
            key=uploader_key,
        )

        if uploaded:
            st.markdown("**Selected files**")
            for item in uploaded:
                already = document_already_indexed(rag, item.name)
                label = f"`{item.name}` · {item.size:,} bytes"
                if already:
                    st.warning(f"{label} — a file with this name is already indexed and will be skipped.")
                else:
                    st.write(label)

            category = st.text_input(
                "Category metadata for uploaded files",
                value=str(getattr(rag, "default_category", "artificial_intelligence")),
                help="Stored in each chunk's metadata and usable in Settings filters.",
            )
            if st.button("Save and index uploaded files", type="primary"):
                try:
                    with st.status("Saving and indexing uploaded files...", expanded=True) as status_box:
                        st.write("Saving files to documents/uploads/...")
                        st.write("Chunking, embedding, and writing new chunks to ChromaDB...")
                        result = ingest_uploaded_files(
                            rag,
                            uploaded,
                            category=(category or "").strip() or None,
                        )
                        status_box.update(label="Ingestion complete", state="complete", expanded=False)
                    st.session_state["last_ingest_result"] = result
                    st.session_state["uploader_version"] = (
                        int(st.session_state.get("uploader_version", 0)) + 1
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Upload/ingestion failed: {exc}")

        st.divider()
        st.subheader("Rebuild index")
        st.warning(
            "Rebuilding deletes and recreates the configured collection, then "
            "re-indexes every supported file under `documents/` (including uploads). "
            "Unchanged chunk content keeps its existing chunk IDs where possible."
        )
        confirm = st.checkbox(
            "I understand this will rebuild the existing collection.",
            key="confirm_rebuild",
        )
        if st.button(
            "Rebuild index from documents folder",
            type="primary",
            disabled=not confirm,
        ):
            try:
                with st.status("Rebuilding index in place...", expanded=True) as status_box:
                    st.write("Loading supported files from documents/...")
                    st.write("Chunking, embedding, and writing to ChromaDB...")
                    st.write("Rebuilding the in-memory BM25 index...")
                    result = rebuild_index(rag)
                    status_box.update(label="Index rebuild complete", state="complete", expanded=False)
                st.session_state["last_rebuild_result"] = result
                st.rerun()
            except Exception as exc:
                st.error(f"Index rebuild failed: {exc}")

    else:
        st.subheader("Indexed documents")
        st.caption("Unavailable because the backend could not be initialized.")
        if init_error:
            st.code(f"{type(init_error).__name__}: {init_error}")

    st.subheader("Document deletion")
    st.info(
        "Per-document deletion is not supported by the current backend. To remove "
        "a document, delete its file from `documents/` and rebuild the index. "
        "The frontend does not pretend to delete chunks."
    )

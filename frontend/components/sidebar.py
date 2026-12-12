"""Sidebar branding and live system information for PRO-RAG."""

from __future__ import annotations

import streamlit as st

from frontend.services.rag_service import (
    DB_PATH,
    check_backend_status,
    get_config,
    get_index_stats,
)
from frontend.utils.session_state import clear_conversation, get_rag, reset_rag


def _render_system_info() -> None:
    cfg = get_config()
    st.markdown("**System**")

    rag = st.session_state.get("rag")
    indexed_chunk_count = "N/A"
    indexed_doc_count = "N/A"
    connection_label = "Not initialized"
    connection_state = "warning"

    if rag is not None:
        try:
            stats = get_index_stats(rag)
            indexed_chunk_count = stats.get("total_chunks", "N/A")
            indexed_doc_count = stats.get("total_documents", "N/A")
            status = check_backend_status(rag)
            connection_label = status.message
            connection_state = "ok" if status.ok else "error"
        except Exception as exc:
            connection_label = f"Error: {type(exc).__name__}"
            connection_state = "error"
    elif not cfg["api_key_configured"]:
        connection_label = "API key missing"
        connection_state = "error"
    elif st.session_state.get("rag_error"):
        connection_label = "Initialization failed"
        connection_state = "error"
    elif DB_PATH.exists():
        connection_label = "Ready (initializes on first use)"
        connection_state = "info"
    else:
        connection_label = "Index not found"
        connection_state = "error"

    rows = [
        ("LLM provider", cfg["llm_provider"]),
        ("Model", cfg["llm_model"]),
        ("Embedding model", cfg["embedding_model"]),
        ("Vector store", f"{cfg['vector_db']} · {cfg['collection_name']}"),
        ("Indexed documents", indexed_doc_count),
        ("Indexed chunks", indexed_chunk_count),
    ]
    for label, value in rows:
        st.caption(label)
        st.markdown(value)

    st.caption("Backend connection")
    if connection_state == "ok":
        st.success(connection_label)
    elif connection_state == "info":
        st.info(connection_label)
    elif connection_state == "warning":
        st.warning(connection_label)
    else:
        st.error(connection_label)

    if st.session_state.get("rag_error"):
        with st.expander("Initialization error", expanded=False):
            st.code(str(st.session_state["rag_error"]))


def render_sidebar() -> None:
    """Render secondary controls and live system information."""
    with st.sidebar:
        st.markdown('<div class="prorag-brand">PRO-RAG</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="prorag-subtitle">Advanced Document Intelligence</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        _render_system_info()

        st.divider()
        if st.button("Clear conversation", width="stretch"):
            clear_conversation()
            st.rerun()

        if st.button("Reconnect backend", width="stretch"):
            reset_rag()
            st.rerun()

        st.caption("Phase 1 · frontend connected to the existing RAG backend.")

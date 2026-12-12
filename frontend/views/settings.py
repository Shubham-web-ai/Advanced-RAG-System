"""Settings page for PRO-RAG."""

from __future__ import annotations

import os
from typing import Any, Dict, List

import streamlit as st

from frontend.services.rag_service import (
    DEFAULT_TOP_K,
    check_backend_status,
    get_config,
    get_filter_options,
    validate_filters,
)
from frontend.utils.session_state import (
    clear_filters,
    get_rag,
    set_retrieval_settings,
)


def _values_for(filters: Dict[str, Any], field: str) -> List[str]:
    value = filters.get(field)
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, dict):
        if "$in" in value and isinstance(value["$in"], list):
            return [str(item) for item in value["$in"]]
        if "$eq" in value:
            return [str(value["$eq"])]
    return [str(value)]


def _build_filters(
    filenames: List[str],
    categories: List[str],
    document_ids: List[str],
    page_number: int,
) -> Dict[str, Any]:
    filters: Dict[str, Any] = {}
    if filenames:
        filters["filename"] = filenames[0] if len(filenames) == 1 else filenames
    if categories:
        filters["category"] = categories[0] if len(categories) == 1 else categories
    if document_ids:
        filters["document_id"] = (
            document_ids[0] if len(document_ids) == 1 else document_ids
        )
    if page_number and page_number > 0:
        filters["page_number"] = int(page_number)
    return filters


def render() -> None:
    st.title("Settings")
    st.caption(
        "Runtime configuration for the frontend. Secrets remain in environment "
        "variables and are never displayed."
    )

    cfg = get_config()
    rag = None
    rag_error = None
    try:
        rag = get_rag()
    except Exception as exc:
        rag_error = f"{type(exc).__name__}: {exc}"

    st.subheader("Backend configuration (read-only)")
    llm_model = getattr(getattr(rag, "llm", None), "model_name", None) or cfg["llm_model"]
    embedding_model = (
        getattr(getattr(rag, "embeddings", None), "model_name", None)
        or cfg["embedding_model"]
    )
    distance_metric = getattr(
        getattr(rag, "score_config", None), "distance_metric", "unavailable"
    )

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**LLM provider**  \n{cfg['llm_provider']}")
            st.markdown(f"**LLM model**  \n`{llm_model}`")
            st.markdown(f"**Embedding model**  \n`{embedding_model}`")
            st.markdown(f"**Chunking**  \n{cfg['chunk_size']} chars / {cfg['chunk_overlap']} overlap")
        with c2:
            st.markdown(f"**Vector database**  \n{cfg['vector_db']}")
            st.markdown(f"**Collection**  \n`{cfg['collection_name']}`")
            st.markdown(f"**Distance metric**  \n`{distance_metric}`")
            st.markdown(f"**Documents directory**  \n`{cfg['documents_dir']}`")
            st.markdown(f"**Uploads directory**  \n`{cfg['uploads_dir']}`")

    st.markdown("**API key status**")
    if cfg["api_key_configured"]:
        st.success("GROQ_API_KEY is configured (value hidden).")
    else:
        st.error("GROQ_API_KEY is not configured. Set it in the project .env file.")
    if rag_error:
        st.warning(f"Backend initialization error: {rag_error}")

    st.subheader("Retrieval settings")
    st.caption(
        "Top-K is passed to each `ask()` call on the single cached backend "
        "instance; changing it does not rebuild the index."
    )

    st.session_state.setdefault(
        "settings_top_k", int(st.session_state.get("top_k", DEFAULT_TOP_K))
    )
    st.session_state.setdefault(
        "settings_show_inspector",
        bool(st.session_state.get("show_retrieval_inspector", True)),
    )

    top_k = st.number_input(
        "Retrieval Top-K (final chunks)",
        min_value=1,
        max_value=10,
        step=1,
        key="settings_top_k",
        help="Passed to the existing AdvancedRAG pipeline as top_k/final_k.",
    )
    show_inspector = st.toggle(
        "Show retrieval inspector under chat responses",
        key="settings_show_inspector",
        help=(
            "The inspector is always collapsed by default. Disabling hides it "
            "entirely for new responses."
        ),
    )

    st.subheader("Metadata filters (optional)")
    st.caption(
        "Filters are validated by the backend's own metadata validator and "
        "applied to retrieval (vector and BM25) for subsequent chat questions."
    )

    current_filters = st.session_state.get("metadata_filters") or {}
    options = {"filenames": [], "categories": [], "document_ids": [], "pages": []}
    if rag is not None:
        try:
            options = get_filter_options(rag)
        except Exception as exc:
            st.warning(f"Could not read filter options from the index: {exc}")

    current_filenames = [
        value for value in _values_for(current_filters, "filename")
        if value in options["filenames"]
    ]
    current_categories = [
        value for value in _values_for(current_filters, "category")
        if value in options["categories"]
    ]
    current_document_ids = [
        value for value in _values_for(current_filters, "document_id")
        if value in options["document_ids"]
    ]
    try:
        current_page = int(current_filters.get("page_number") or 0)
    except (TypeError, ValueError):
        current_page = 0
    if options["pages"] and current_page not in options["pages"]:
        current_page = 0

    st.session_state.setdefault("filter_filenames", current_filenames)
    st.session_state.setdefault("filter_categories", current_categories)
    st.session_state.setdefault("filter_document_ids", current_document_ids)
    st.session_state.setdefault("filter_page_number", current_page)

    filter_filenames = st.multiselect(
        "Filenames (any of)",
        options=options["filenames"],
        key="filter_filenames",
        disabled=not options["filenames"],
    )
    filter_categories = st.multiselect(
        "Categories (any of)",
        options=options["categories"],
        key="filter_categories",
        disabled=not options["categories"],
    )
    filter_document_ids = st.multiselect(
        "Document IDs (any of)",
        options=options["document_ids"],
        key="filter_document_ids",
        disabled=not options["document_ids"],
    )
    filter_page = st.number_input(
        "Page number (0 = any page)",
        min_value=0,
        max_value=100000,
        step=1,
        key="filter_page_number",
        help="Only applies when the indexed metadata includes page_number.",
    )

    preview_filters = _build_filters(
        filter_filenames,
        filter_categories,
        filter_document_ids,
        int(filter_page),
    )
    st.markdown("**Filters that will be applied**")
    st.json(preview_filters if preview_filters else {})

    apply_col, reset_col, test_col = st.columns(3)
    with apply_col:
        apply_clicked = st.button("Apply settings", type="primary", width="stretch")
    with reset_col:
        reset_clicked = st.button("Reset filters", width="stretch")
    with test_col:
        test_clicked = st.button("Test backend connection", width="stretch")

    if apply_clicked:
        try:
            validated = validate_filters(preview_filters) or {}
            set_retrieval_settings(
                top_k=int(top_k),
                show_inspector=bool(show_inspector),
                filters=validated,
            )
            st.success("Settings applied.")
            st.json(validated if validated else {})
        except Exception as exc:
            st.error(f"Invalid metadata filters: {exc}")

    if reset_clicked:
        clear_filters()
        st.session_state["filter_filenames"] = []
        st.session_state["filter_categories"] = []
        st.session_state["filter_document_ids"] = []
        st.session_state["filter_page_number"] = 0
        st.rerun()

    if test_clicked:
        status = check_backend_status(rag)
        if status.ok:
            st.success(f"Backend status: {status.message}")
        else:
            st.error(f"Backend status: {status.message}")
        st.json(status.details)

    st.subheader("Environment")
    st.info("API keys are loaded from the project `.env` file and are never displayed.")
    st.markdown(f"**Working directory (app):** `{os.getcwd()}`")
    st.markdown(f"**Project root:** `{cfg['documents_dir'].rsplit(os.sep + 'documents', 1)[0]}`")

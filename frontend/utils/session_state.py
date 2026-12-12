"""Session state helpers for the Streamlit frontend.

Only UI state and the single cached backend resource are stored here. User
answers, retrieval results, and evaluation metrics are never cached across
requests beyond the current browser session.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from frontend.services.rag_service import (
    DEFAULT_TOP_K,
    clear_rag_cache,
    get_cached_rag,
    get_config,
)


def init_session_state() -> None:
    """Initialize Streamlit session state keys used across pages."""
    defaults: Dict[str, Any] = {
        "messages": [],  # {role, content, sources, retrieval, stats, latency_ms, ...}
        "rag": None,  # populated lazily by get_rag()
        "rag_error": None,
        "config": get_config(),
        "top_k": DEFAULT_TOP_K,
        "show_retrieval_inspector": True,
        "metadata_filters": {},
        "last_retrieval": None,
        "analytics": {"queries": []},
        "last_eval_result": None,
        "eval_k": 4,
        "eval_include_llm": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_rag():
    """Return the single cached ``AdvancedRAG`` instance, initializing lazily."""
    init_session_state()
    try:
        rag = get_cached_rag()
        st.session_state["rag"] = rag
        st.session_state["rag_error"] = None
        return rag
    except Exception as exc:
        st.session_state["rag"] = None
        st.session_state["rag_error"] = f"{type(exc).__name__}: {exc}"
        raise


def reset_rag() -> None:
    """Drop the cached backend and clear its session reference."""
    clear_rag_cache()
    st.session_state["rag"] = None
    st.session_state["rag_error"] = None


def get_top_k() -> int:
    try:
        return max(1, int(st.session_state.get("top_k", DEFAULT_TOP_K)))
    except (TypeError, ValueError):
        return DEFAULT_TOP_K


def get_active_filters() -> Dict[str, Any]:
    filters = st.session_state.get("metadata_filters") or {}
    return dict(filters) if isinstance(filters, dict) else {}


def set_retrieval_settings(
    *,
    top_k: int,
    show_inspector: bool,
    filters: Optional[Dict[str, Any]] = None,
) -> None:
    st.session_state["top_k"] = max(1, int(top_k))
    st.session_state["show_retrieval_inspector"] = bool(show_inspector)
    st.session_state["metadata_filters"] = dict(filters or {})


def clear_filters() -> None:
    st.session_state["metadata_filters"] = {}


def clear_conversation() -> None:
    st.session_state["messages"] = []
    st.session_state["last_retrieval"] = None


def add_message(message: Dict[str, Any]) -> None:
    st.session_state.setdefault("messages", [])
    st.session_state["messages"].append(message)


def record_query_metric(entry: Dict[str, Any]) -> None:
    st.session_state.setdefault("analytics", {"queries": []})
    st.session_state["analytics"].setdefault("queries", [])
    st.session_state["analytics"]["queries"].append(entry)


def get_messages() -> List[Dict[str, Any]]:
    return st.session_state.get("messages", [])

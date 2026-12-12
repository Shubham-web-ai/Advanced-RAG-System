"""Source citation rendering components."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from frontend.utils.formatting import format_optional_int, short_text


def render_sources(sources: List[Dict[str, Any]]) -> None:
    """Render source citations from backend metadata."""
    if not sources:
        st.info("No sources available.")
        return

    st.markdown("**Sources**")
    for src in sources:
        source_id = src.get("source_id", "?")
        doc_name = src.get("document_name") or src.get("source") or "Unavailable"
        page_raw = src.get("page_number")
        page = format_optional_int(page_raw)
        page_label = f"page {page}" if page_raw is not None else "page unavailable"
        excerpt = src.get("excerpt") or ""
        source_ref = src.get("source")

        label = f"[Source {source_id}] {doc_name} - {page_label}"
        with st.expander(label, expanded=False):
            meta_lines = [
                f"**Document:** {doc_name}",
                f"**Page:** {page_label}",
            ]
            if source_ref:
                meta_lines.append(f"**Reference:** `{source_ref}`")

            st.markdown("\n\n".join(meta_lines))
            if excerpt:
                st.markdown("**Excerpt**")
                st.markdown(f"> {short_text(excerpt, 600)}")

"""Chat rendering components."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

from frontend.components.source_cards import render_sources


def render_chat_history(messages: List[Dict[str, Any]]) -> None:
    """Render existing chat messages from session state."""
    for msg in messages:
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant":
                if "sources" in msg:
                    render_sources(msg.get("sources") or [])
                elif msg.get("error"):
                    st.info("No sources available.")

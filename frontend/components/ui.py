"""Shared UI helpers for the PRO-RAG Streamlit frontend."""

from __future__ import annotations

import streamlit as st


def apply_global_styles() -> None:
    """Apply small brand/layout touches; colors come from .streamlit/config.toml."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1rem;
        }
        .prorag-brand {
            font-size: 1.55rem;
            font-weight: 750;
            letter-spacing: 0.03em;
            margin-bottom: 0.1rem;
        }
        .prorag-subtitle {
            color: #93a1b8;
            font-size: 0.84rem;
            margin-bottom: 1.1rem;
        }
        .prorag-kicker {
            color: #8b9bb4;
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
        }
        .prorag-source {
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            background: rgba(148, 163, 184, 0.045);
        }
        .muted {
            color: #93a1b8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, caption: str | None = None) -> None:
    st.title(title)
    if caption:
        st.caption(caption)

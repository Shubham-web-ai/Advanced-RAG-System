"""Streamlit entry point for the PRO-RAG frontend."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when running:
#   streamlit run frontend/streamlit_app.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.sidebar import render_sidebar
from frontend.components.ui import apply_global_styles
from frontend.views import analytics, chat, documents, evaluation, settings
from frontend.services.rag_service import FAVICON_PATH, LOGO_PATH
from frontend.utils.session_state import init_session_state


st.set_page_config(
    page_title="PRO-RAG | Advanced Document Intelligence",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else "📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    init_session_state()
    apply_global_styles()

    if LOGO_PATH.exists():
        st.logo(str(LOGO_PATH), size="large")

    navigation = {
        "Workspace": [
            st.Page(
                chat.render,
                title="Chat",
                icon=":material/chat:",
                url_path="chat",
                default=True,
            ),
            st.Page(
                documents.render,
                title="Documents",
                icon=":material/description:",
                url_path="documents",
            ),
            st.Page(
                analytics.render,
                title="Retrieval Analytics",
                icon=":material/query_stats:",
                url_path="retrieval-analytics",
            ),
        ],
        "Quality": [
            st.Page(
                evaluation.render,
                title="Evaluation",
                icon=":material/rule:",
                url_path="evaluation",
            ),
        ],
        "Configuration": [
            st.Page(
                settings.render,
                title="Settings",
                icon=":material/settings:",
                url_path="settings",
            ),
        ],
    }

    page = st.navigation(navigation)
    render_sidebar()
    page.run()


if __name__ == "__main__":
    main()

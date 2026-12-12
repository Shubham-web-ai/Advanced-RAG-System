"""Retrieval inspector: transparent retrieval, reranking, and context details."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from frontend.utils.formatting import format_score, short_text


def _format_ms(value: Any) -> str:
    try:
        return f"{float(value):.0f} ms"
    except (TypeError, ValueError):
        return "N/A"


def _render_query_expansions(expansions: Dict[str, Any]) -> None:
    if not expansions:
        st.caption("No query expansion data available for this response.")
        return
    for label, values in expansions.items():
        st.markdown(f"**{label}**")
        if isinstance(values, list):
            if values:
                for value in values:
                    st.markdown(f"- {value}")
            else:
                st.caption("None returned")
        else:
            st.write(values if values else "None returned")


def _render_stats(stats: Dict[str, Any]) -> None:
    if not stats:
        st.caption("No retrieval statistics available.")
        return
    rows = [{"Metric": key, "Value": value} for key, value in stats.items()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_candidates(documents: List[Dict[str, Any]]) -> None:
    if not documents:
        st.caption("No retrieved document details available.")
        return

    rows = []
    for doc in documents:
        rows.append(
            {
                "Rank": doc.get("rank"),
                "Chunk ID": doc.get("chunk_id"),
                "Document ID": doc.get("document_id"),
                "Filename": doc.get("filename") or "unavailable",
                "Page": doc.get("page_number") if doc.get("page_number") is not None else "unavailable",
                "Category": doc.get("category") or "unavailable",
                "Score type": doc.get("score_type"),
                "Distance metric": doc.get("distance_metric") or "unavailable",
                "Raw score / distance": doc.get("raw_score"),
                "Normalized relevance (0-1)": doc.get("normalized_score"),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.caption(
        "Raw vector distance is not a percentage. Normalized relevance is a "
        "bounded 0-1 score derived from the configured distance metric. "
        "BM25 raw scores are also unnormalized; compare normalized values only."
    )

    with st.expander("Candidate metadata and full retrieved text", expanded=False):
        for doc in documents:
            rank = doc.get("rank", "?")
            title = (
                f"Rank {rank} · {doc.get('filename') or 'unavailable'} · "
                f"page {doc.get('page_number') if doc.get('page_number') is not None else 'unavailable'}"
            )
            st.markdown(f"**{title}**")
            st.caption(
                f"chunk_id={doc.get('chunk_id') or 'unavailable'} · "
                f"document_id={doc.get('document_id') or 'unavailable'} · "
                f"raw={format_score(doc.get('raw_score'))} · "
                f"normalized={format_score(doc.get('normalized_score'))}"
            )
            metadata = doc.get("metadata") or {}
            if metadata:
                with st.expander("Metadata", expanded=False):
                    st.json(metadata)
            text = doc.get("text") or doc.get("excerpt") or ""
            if text:
                st.write(short_text(text, 1200))
            else:
                st.caption("Retrieved text unavailable.")
            breakdown = doc.get("score_breakdown") or {}
            if breakdown:
                with st.expander("Score breakdown", expanded=False):
                    st.json(breakdown)
            st.divider()


def _render_compressed_context(
    compressed_documents: List[Dict[str, Any]],
    llm_context_text: str,
) -> None:
    if not compressed_documents:
        st.caption("No compressed context items were passed to the answering model.")
        return

    rows = []
    for doc in compressed_documents:
        rows.append(
            {
                "Context #": doc.get("context_index"),
                "Rank": doc.get("rank"),
                "Chunk ID": doc.get("chunk_id"),
                "Filename": doc.get("filename") or "unavailable",
                "Page": doc.get("page_number") if doc.get("page_number") is not None else "unavailable",
                "Normalized relevance": doc.get("normalized_score"),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with st.expander("Exact final LLM context", expanded=False):
        if llm_context_text:
            st.code(llm_context_text, language="text", height=360)
        else:
            st.caption("Exact context text was not returned by the backend.")

    with st.expander("Compressed context items", expanded=False):
        for doc in compressed_documents:
            st.markdown(
                f"**Context {doc.get('context_index')} · "
                f"{doc.get('filename') or 'unavailable'} · "
                f"page {doc.get('page_number') if doc.get('page_number') is not None else 'unavailable'}**"
            )
            st.caption(
                f"chunk_id={doc.get('chunk_id') or 'unavailable'} · "
                f"normalized={format_score(doc.get('normalized_score'))}"
            )
            supporting = doc.get("supporting_excerpt")
            if supporting:
                st.markdown("**Supporting excerpt selected by compression**")
                st.write(supporting)
            st.markdown("**Compressed text passed to the model**")
            st.write(short_text(doc.get("text") or "", 1600))
            metadata = doc.get("metadata") or {}
            if metadata:
                with st.expander("Metadata", expanded=False):
                    st.json(metadata)
            st.divider()


def render_retrieval_inspector(
    *,
    retrieval: Dict[str, Any],
    stats: Dict[str, Any],
    answer_meta: Dict[str, Any] | None = None,
) -> None:
    """Render expandable retrieval/debug details (collapsed by default)."""
    answer_meta = answer_meta or {}
    with st.expander("View Retrieval Details", expanded=False):
        st.markdown("#### Retrieval summary")
        cols = st.columns(4)
        cols[0].metric("Selected docs", stats.get("selected_documents", "N/A"), border=True)
        cols[1].metric("Generated queries", stats.get("generated_queries", "N/A"), border=True)
        cols[2].metric("Fused unique", stats.get("unique_fused_documents", "N/A"), border=True)
        cols[3].metric("Retrieval latency", _format_ms(stats.get("retrieval_latency_ms")), border=True)

        cols2 = st.columns(4)
        cols2[0].metric("Rerank candidates", stats.get("reranking_candidates", "N/A"), border=True)
        cols2[1].metric("Compressed context", stats.get("compressed_documents", "N/A"), border=True)
        cols2[2].metric("Rejected by compression", stats.get("compressed_rejected", "N/A"), border=True)
        cols2[3].metric("End-to-end latency", _format_ms(answer_meta.get("latency_ms") or stats.get("total_latency_ms")), border=True)

        if answer_meta.get("has_sufficient_evidence") is not None:
            if answer_meta["has_sufficient_evidence"]:
                st.badge("Grounded answer with verified sources", color="green", icon=":material/verified:")
            else:
                st.badge("Insufficient evidence", color="orange", icon=":material/warning:")

        st.markdown("#### Original query")
        st.write(retrieval.get("original_query") or "Not available in payload")

        st.markdown("#### Transformed queries")
        _render_query_expansions(retrieval.get("query_expansions") or {})

        st.markdown("#### Retrieval and reranking stats")
        _render_stats(stats)

        st.markdown("#### Retrieved candidates and scores")
        _render_candidates(retrieval.get("retrieval_results") or [])

        st.markdown("#### Final context passed to the answering LLM")
        _render_compressed_context(
            retrieval.get("compressed_documents") or [],
            retrieval.get("llm_context_text") or "",
        )

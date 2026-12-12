"""Retrieval analytics page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.components.metrics import render_metric_cards
from frontend.services.rag_service import get_index_stats, list_indexed_documents
from frontend.utils.session_state import get_rag


def _numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def render() -> None:
    st.title("Retrieval Analytics")
    st.caption(
        "Live index metrics plus actual retrieval metrics recorded during this "
        "browser session. Nothing is randomly generated or persisted."
    )

    rag = None
    try:
        rag = get_rag()
    except Exception as exc:
        st.warning(f"Backend not initialized: {exc}")

    st.subheader("Index metrics (live)")
    if rag is not None:
        try:
            stats = get_index_stats(rag)
            docs = list_indexed_documents(rag)
            render_metric_cards(
                [
                    {"label": "Indexed documents", "value": stats.get("total_documents", 0)},
                    {"label": "Indexed chunks", "value": stats.get("total_chunks", 0)},
                    {"label": "Unique doc IDs", "value": stats.get("unique_document_ids", 0)},
                    {"label": "Distance metric", "value": stats.get("distance_metric", "unknown")},
                ]
            )
            if docs:
                df_docs = pd.DataFrame(
                    [
                        {
                            "Filename": doc["filename"],
                            "Chunks": doc["chunk_count"],
                            "Pages": doc["page_count"] or 0,
                        }
                        for doc in docs
                    ]
                )
                st.markdown("**Chunks per document**")
                st.bar_chart(
                    df_docs,
                    x="Filename",
                    y="Chunks",
                    horizontal=True,
                    width="stretch",
                )
        except Exception as exc:
            st.error(f"Failed to load index metrics: {exc}")
    else:
        st.info("Index metrics are unavailable until the backend initializes.")

    st.subheader("Session retrieval metrics (actual usage)")
    queries = st.session_state.get("analytics", {}).get("queries", [])
    if not queries:
        st.info(
            "No retrieval requests have been recorded in this session yet. Ask "
            "questions in Chat to populate analytics. Historical analytics "
            "persistence is not implemented in the current backend."
        )
        return

    df = _numeric(
        pd.DataFrame(queries),
        [
            "latency_ms",
            "retrieval_latency_ms",
            "total_pipeline_latency_ms",
            "retrieved_count",
            "generated_queries",
            "unique_fused_documents",
            "compressed_documents",
            "top_score",
        ],
    )

    total_requests = len(df)
    avg_latency = df["latency_ms"].mean() if "latency_ms" in df else None
    avg_retrieval_latency = (
        df["retrieval_latency_ms"].mean() if "retrieval_latency_ms" in df else None
    )
    avg_retrieved = (
        df["retrieved_count"].mean() if "retrieved_count" in df else None
    )
    evidence_rate = None
    if "has_sufficient_evidence" in df.columns:
        evidence_rate = df["has_sufficient_evidence"].fillna(False).astype(bool).mean()

    render_metric_cards(
        [
            {"label": "Retrieval requests (session)", "value": total_requests},
            {
                "label": "Avg end-to-end latency",
                "value": f"{avg_latency:.0f} ms" if pd.notna(avg_latency) else "N/A",
            },
            {
                "label": "Avg retrieval latency",
                "value": (
                    f"{avg_retrieval_latency:.0f} ms"
                    if pd.notna(avg_retrieval_latency)
                    else "N/A"
                ),
            },
            {
                "label": "Avg retrieved docs/query",
                "value": f"{avg_retrieved:.2f}" if pd.notna(avg_retrieved) else "N/A",
            },
            {
                "label": "Grounded-answer rate",
                "value": f"{evidence_rate:.0%}" if evidence_rate is not None else "N/A",
            },
        ]
    )

    chart_df = df.copy()
    chart_df.insert(0, "Request", [f"Q{i}" for i in range(1, len(chart_df) + 1)])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Retrieval latency (ms)**")
        if "retrieval_latency_ms" in chart_df and chart_df["retrieval_latency_ms"].notna().any():
            st.line_chart(
                chart_df.dropna(subset=["retrieval_latency_ms"]),
                x="Request",
                y="retrieval_latency_ms",
                width="stretch",
            )
        else:
            st.caption("No retrieval latency data available.")

    with c2:
        st.markdown("**Retrieved documents per query**")
        if "retrieved_count" in chart_df and chart_df["retrieved_count"].notna().any():
            st.bar_chart(
                chart_df.dropna(subset=["retrieved_count"]),
                x="Request",
                y="retrieved_count",
                width="stretch",
            )
        else:
            st.caption("No retrieved-count data available.")

    st.markdown("**Top normalized relevance score per query**")
    if "top_score" in chart_df and chart_df["top_score"].notna().any():
        st.bar_chart(
            chart_df.dropna(subset=["top_score"]),
            x="Request",
            y="top_score",
            width="stretch",
        )
        st.caption(
            "Shows the top normalized relevance score (0-1) per query from actual "
            "retrieval results. Raw vector distances are not percentages."
        )
    else:
        st.caption("No score data available yet.")

    candidate_scores: list[float] = []
    for entry in queries:
        for val in entry.get("all_scores") or []:
            try:
                candidate_scores.append(float(val))
            except (TypeError, ValueError):
                pass
    if not candidate_scores and "top_score" in chart_df:
        candidate_scores = [float(v) for v in chart_df["top_score"].dropna().tolist()]

    if candidate_scores:
        st.markdown("**Retrieval score distribution (normalized 0–1)**")
        bins = [
            ("0.00–0.25", 0.0, 0.25),
            ("0.25–0.50", 0.25, 0.50),
            ("0.50–0.75", 0.50, 0.75),
            ("0.75–1.00", 0.75, 1.01),
        ]
        dist_rows = [
            {
                "Score Bucket": label,
                "Chunks": sum(1 for s in candidate_scores if low <= s < high),
            }
            for label, low, high in bins
        ]
        st.bar_chart(
            pd.DataFrame(dist_rows),
            x="Score Bucket",
            y="Chunks",
            width="stretch",
        )

    with st.expander("Session query log", expanded=False):
        display_cols = [
            col
            for col in [
                "question",
                "retrieved_count",
                "retrieval_latency_ms",
                "latency_ms",
                "has_sufficient_evidence",
                "top_score",
                "filters",
            ]
            if col in df.columns
        ]
        st.dataframe(df[display_cols], width="stretch", hide_index=True)

    st.caption(
        "Analytics are session-local (Streamlit session state) and reset when the "
        "session ends. The current backend does not persist retrieval history."
    )

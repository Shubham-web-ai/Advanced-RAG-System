"""Evaluation page for PRO-RAG Phase 1."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.services.rag_service import get_config, load_dataset, run_evaluation
from frontend.utils.session_state import get_rag


def _summary_rows(strategies: dict) -> list[dict]:
    rows = []
    for name, summary in strategies.items():
        rows.append(
            {
                "Strategy": name,
                "Precision@K": round(summary.get("precision_at_k", 0.0), 4),
                "Recall@K": round(summary.get("recall_at_k", 0.0), 4),
                "MRR": round(summary.get("mrr", 0.0), 4),
                "Page hit rate": round(summary.get("page_hit_rate", 0.0), 4),
                "Context relevance (answerable)": round(
                    summary.get("context_relevance_answerable", 0.0), 4
                ),
                "Context relevance (unanswerable)": round(
                    summary.get("context_relevance_unanswerable", 0.0), 4
                ),
                "Avg latency (ms)": round(summary.get("avg_latency_ms", 0.0), 2),
                "P95 latency (ms)": round(summary.get("p95_latency_ms", 0.0), 2),
            }
        )
    return rows


def render() -> None:
    st.title("Evaluation")
    st.caption(
        "Run the existing Phase 1 retrieval evaluation against the real dataset "
        "and the live ChromaDB index. Results are not fabricated."
    )

    cfg = get_config()
    st.markdown("**Evaluation dataset**")
    st.code(cfg.get("dataset_path", "N/A"), language="text")

    try:
        cases = load_dataset()
        answerable = sum(1 for case in cases if case.answerable)
        unanswerable = len(cases) - answerable
        c1, c2, c3 = st.columns(3)
        c1.metric("Dataset cases", len(cases), border=True)
        c2.metric("Answerable", answerable, border=True)
        c3.metric("Unanswerable", unanswerable, border=True)
    except Exception as exc:
        st.error(f"Failed to load evaluation dataset: {exc}")
        return

    st.subheader("Run retrieval evaluation")
    st.caption(
        "Calls `evaluation.evaluate.compare_retrievers()` and compares baseline "
        "vector retrieval with hybrid vector + BM25 + RRF retrieval. Enabling the "
        "full advanced strategy adds LLM query expansion and reranking calls."
    )

    include_llm = st.checkbox(
        "Include full advanced RAG strategy (LLM query expansion + reranking; slower)",
        key="eval_include_llm",
    )
    if include_llm:
        st.warning("The full advanced strategy makes many LLM calls and can take several minutes.")

    k = st.slider(
        "Top-K evaluation cutoff",
        min_value=1,
        max_value=10,
        step=1,
        key="eval_k",
    )

    try:
        rag = get_rag()
    except Exception as exc:
        st.error(f"Backend initialization failed; cannot run evaluation: {exc}")
        st.info("Ensure GROQ_API_KEY is configured and dependencies are installed.")
        return

    if st.button("Run retrieval evaluation", type="primary"):
        strategy_count = 3 if include_llm else 2
        progress_bar = st.progress(0.0, text="Preparing evaluation...")
        completed_by_strategy: dict[str, int] = {}

        def _on_progress(strategy_name: str, completed: int, total: int) -> None:
            completed_by_strategy[strategy_name] = completed
            fraction = sum(completed_by_strategy.values()) / max(
                1, strategy_count * total
            )
            progress_bar.progress(
                min(1.0, fraction),
                text=f"{strategy_name}: {completed}/{total} cases",
            )

        try:
            with st.status("Running evaluation...", expanded=True) as status_box:
                st.write("Loading dataset and initializing retrieval strategies...")
                st.write("Running baseline vector retrieval...")
                st.write("Running hybrid vector + BM25 + RRF retrieval...")
                if include_llm:
                    st.write("Running full advanced retrieval with LLM stages...")
                st.write("Computing Precision@K, Recall@K, MRR, page hits, and context relevance...")
                result = run_evaluation(
                    rag,
                    k=int(k),
                    include_llm_stages=bool(include_llm),
                    progress_callback=_on_progress,
                )
                progress_bar.progress(1.0, text="Evaluation complete")
                status_box.update(label="Evaluation complete", state="complete", expanded=False)
            st.session_state["last_eval_result"] = result
            st.success("Evaluation completed using the real dataset and live index.")
        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
            st.caption(
                "If this is due to a missing API key, model, or network issue, fix the "
                "backend environment and retry."
            )

    result = st.session_state.get("last_eval_result")
    if not result:
        st.info("No evaluation has been run in this session yet.")
        return

    comparison = result["comparison"]
    strategies = comparison.get("strategies", {})

    header_left, header_right = st.columns([3, 1])
    with header_left:
        st.subheader("Results summary")
    with header_right:
        if st.button("Clear result", width="stretch"):
            st.session_state["last_eval_result"] = None
            st.rerun()

    rows = _summary_rows(strategies)
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    deltas = comparison.get("baseline_vs_hybrid_delta", {})
    if deltas:
        st.markdown("**Baseline vs hybrid delta**")
        delta_cols = st.columns(5)
        delta_cols[0].metric(
            "Precision@K delta", f"{deltas.get('precision_at_k_delta', 0.0):+.4f}"
        )
        delta_cols[1].metric(
            "Recall@K delta", f"{deltas.get('recall_at_k_delta', 0.0):+.4f}"
        )
        delta_cols[2].metric("MRR delta", f"{deltas.get('mrr_delta', 0.0):+.4f}")
        delta_cols[3].metric(
            "Context relevance delta",
            f"{deltas.get('context_relevance_delta', 0.0):+.4f}",
        )
        delta_cols[4].metric(
            "Avg latency delta (ms)",
            f"{deltas.get('avg_latency_ms_delta', 0.0):+.2f}",
        )

    st.markdown("**Diagnostic top scores (answerable vs unanswerable)**")
    diagnostic_rows = [
        {
            "Strategy": name,
            "Avg top score (answerable)": round(
                summary.get("avg_top_score_answerable", 0.0), 4
            ),
            "Avg top score (unanswerable)": round(
                summary.get("avg_top_score_unanswerable", 0.0), 4
            ),
        }
        for name, summary in strategies.items()
    ]
    if diagnostic_rows:
        st.dataframe(pd.DataFrame(diagnostic_rows), width="stretch", hide_index=True)

    st.subheader("Failed or weak cases")
    failed_rows = []
    for name, summary in strategies.items():
        for row in summary.get("per_case_answerable", []):
            if float(row.get("recall_at_k", 0.0)) == 0.0:
                failed_rows.append(
                    {
                        "Strategy": name,
                        "Case": row.get("id"),
                        "Question": row.get("question"),
                        "Precision@K": row.get("precision_at_k"),
                        "Recall@K": row.get("recall_at_k"),
                        "Reciprocal rank": row.get("reciprocal_rank"),
                        "Top normalized score": row.get("top_normalized_score"),
                        "Latency (ms)": round(row.get("latency_ms", 0.0), 2),
                    }
                )
    if failed_rows:
        st.dataframe(pd.DataFrame(failed_rows), width="stretch", hide_index=True)
    else:
        st.success("No answerable cases with Recall@K = 0 for the selected strategies.")

    st.subheader("Per-case results")
    for name, summary in strategies.items():
        with st.expander(f"{name} · per-case details", expanded=False):
            answerable_rows = summary.get("per_case_answerable", [])
            unanswerable_rows = summary.get("per_case_unanswerable", [])
            if answerable_rows:
                st.markdown("**Answerable cases**")
                st.dataframe(
                    pd.DataFrame(answerable_rows), width="stretch", hide_index=True
                )
            if unanswerable_rows:
                st.markdown("**Unanswerable cases**")
                st.dataframe(
                    pd.DataFrame(unanswerable_rows), width="stretch", hide_index=True
                )

    st.subheader("Report")
    report_md = result.get("report_markdown", "")
    st.download_button(
        "Download Markdown report",
        data=report_md,
        file_name="pro_rag_evaluation_report.md",
        mime="text/markdown",
        width="content",
    )
    st.markdown(report_md)

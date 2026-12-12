"""Standalone retrieval evaluation runner and baseline comparison report."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

from evaluation.dataset import EvaluationCase, load_evaluation_dataset
from evaluation.retrieval_metrics import (
    compute_context_relevance,
    match_retrieved_to_expected,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from retrieval.retrieval_scores import ScoredDocument

RetrieverFn = Callable[[EvaluationCase, int], List[ScoredDocument]]
ProgressCallback = Callable[[str, int, int], None]


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def run_retriever_evaluation(
    name: str,
    retriever_fn: RetrieverFn,
    cases: List[EvaluationCase],
    *,
    k: int = 4,
    embeddings: Optional[Any] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Evaluate a retrieval strategy on answerable and unanswerable dataset cases."""
    answerable_results: List[Dict[str, Any]] = []
    unanswerable_results: List[Dict[str, Any]] = []
    latencies_ms: List[float] = []

    for index, case in enumerate(cases, start=1):
        t0 = time.perf_counter()
        retrieved = retriever_fn(case, k)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        ctx_rel = compute_context_relevance(
            case.question,
            retrieved,
            embeddings=embeddings,
        )

        if progress_callback is not None:
            progress_callback(name, index, len(cases))

        if case.answerable:
            flags = match_retrieved_to_expected(retrieved, case.expected_document_ids)
            p_at_k = precision_at_k(flags, k=k)
            r_at_k = recall_at_k(retrieved, case.expected_document_ids, k=k)
            rr = reciprocal_rank(flags)

            expected_pages = set(case.expected_pages)
            page_hit = (
                any(
                    item.metadata.get("page_number") in expected_pages
                    for item in retrieved[:k]
                )
                if expected_pages
                else True
            )

            answerable_results.append(
                {
                    "id": case.id,
                    "question": case.question,
                    "precision_at_k": p_at_k,
                    "recall_at_k": r_at_k,
                    "reciprocal_rank": rr,
                    "context_relevance": ctx_rel,
                    "page_hit": page_hit,
                    "latency_ms": latency_ms,
                    "retrieved_count": len(retrieved),
                    "top_normalized_score": (
                        retrieved[0].normalized_score if retrieved else 0.0
                    ),
                }
            )
        else:
            unanswerable_results.append(
                {
                    "id": case.id,
                    "question": case.question,
                    "context_relevance": ctx_rel,
                    "latency_ms": latency_ms,
                    "retrieved_count": len(retrieved),
                    "top_normalized_score": (
                        retrieved[0].normalized_score if retrieved else 0.0
                    ),
                }
            )

    n_ans = len(answerable_results)
    summary = {
        "name": name,
        "k": k,
        "total_cases": len(cases),
        "answerable_cases": n_ans,
        "unanswerable_cases": len(unanswerable_results),
        "precision_at_k": (
            sum(r["precision_at_k"] for r in answerable_results) / n_ans if n_ans else 0.0
        ),
        "recall_at_k": (
            sum(r["recall_at_k"] for r in answerable_results) / n_ans if n_ans else 0.0
        ),
        "mrr": mean_reciprocal_rank(r["reciprocal_rank"] for r in answerable_results),
        "page_hit_rate": (
            sum(1 for r in answerable_results if r["page_hit"]) / n_ans if n_ans else 0.0
        ),
        "context_relevance_answerable": (
            sum(r["context_relevance"] for r in answerable_results) / n_ans if n_ans else 0.0
        ),
        "context_relevance_unanswerable": (
            sum(r["context_relevance"] for r in unanswerable_results) / len(unanswerable_results)
            if unanswerable_results
            else 0.0
        ),
        "avg_top_score_answerable": (
            sum(r["top_normalized_score"] for r in answerable_results) / n_ans if n_ans else 0.0
        ),
        "avg_top_score_unanswerable": (
            sum(r["top_normalized_score"] for r in unanswerable_results)
            / len(unanswerable_results)
            if unanswerable_results
            else 0.0
        ),
        "avg_latency_ms": sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0,
        "p95_latency_ms": _percentile(latencies_ms, 95.0),
        "per_case_answerable": answerable_results,
        "per_case_unanswerable": unanswerable_results,
    }
    return summary


def compare_retrievers(
    rag: Any,
    cases: List[EvaluationCase],
    *,
    k: int = 4,
    include_llm_stages: bool = False,
    progress_callback: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Compare baseline vector retrieval against improved PRO-RAG retrieval."""
    strategies: Dict[str, RetrieverFn] = {
        "baseline_vector_only": lambda case, top_k: rag.retrieve_baseline(
            case.question,
            top_k=top_k,
            filters=case.metadata_filters,
        ),
        "improved_hybrid_rrf": lambda case, top_k: rag.retrieve_hybrid(
            case.question,
            top_k=top_k,
            filters=case.metadata_filters,
        ),
    }

    if include_llm_stages:
        strategies["full_advanced_rag"] = lambda case, top_k: rag.retrieve(
            case.question,
            top_k=top_k,
            filters=case.metadata_filters,
            use_query_expansion=True,
            use_reranking=True,
        )["documents"]

    reports: Dict[str, Dict[str, Any]] = {}
    for strategy_name, fn in strategies.items():
        reports[strategy_name] = run_retriever_evaluation(
            name=strategy_name,
            retriever_fn=fn,
            cases=cases,
            k=k,
            embeddings=getattr(rag, "embeddings", None),
            progress_callback=progress_callback,
        )

    baseline = reports["baseline_vector_only"]
    improved = reports["improved_hybrid_rrf"]
    deltas = {
        "precision_at_k_delta": improved["precision_at_k"] - baseline["precision_at_k"],
        "recall_at_k_delta": improved["recall_at_k"] - baseline["recall_at_k"],
        "mrr_delta": improved["mrr"] - baseline["mrr"],
        "context_relevance_delta": (
            improved["context_relevance_answerable"] - baseline["context_relevance_answerable"]
        ),
        "avg_latency_ms_delta": improved["avg_latency_ms"] - baseline["avg_latency_ms"],
    }

    return {
        "k": k,
        "strategies": reports,
        "baseline_vs_hybrid_delta": deltas,
    }


def format_evaluation_report(comparison: Dict[str, Any]) -> str:
    """Format retrieval evaluation and baseline-vs-improved comparison as Markdown."""
    k = comparison["k"]
    strategies: Dict[str, Dict[str, Any]] = comparison["strategies"]
    deltas: Dict[str, float] = comparison["baseline_vs_hybrid_delta"]

    lines: List[str] = [
        f"# PRO-RAG Phase 1 Retrieval Evaluation Report (K={k})",
        "",
        "## Strategy Comparison",
        "",
        "| Strategy | Precision@K | Recall@K | MRR | Page Hit | Context Rel (Ans) | Context Rel (Unans) | Avg Latency (ms) | P95 Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, s in strategies.items():
        lines.append(
            f"| {name} | {s['precision_at_k']:.4f} | {s['recall_at_k']:.4f} | "
            f"{s['mrr']:.4f} | {s['page_hit_rate']:.4f} | "
            f"{s['context_relevance_answerable']:.4f} | "
            f"{s['context_relevance_unanswerable']:.4f} | "
            f"{s['avg_latency_ms']:.2f} | {s['p95_latency_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Before vs. After Delta (improved_hybrid_rrf - baseline_vector_only)",
            "",
            f"- Precision@{k} delta: {deltas['precision_at_k_delta']:+.4f}",
            f"- Recall@{k} delta: {deltas['recall_at_k_delta']:+.4f}",
            f"- MRR delta: {deltas['mrr_delta']:+.4f}",
            f"- Context Relevance (answerable) delta: {deltas['context_relevance_delta']:+.4f}",
            f"- Average Retrieval Latency delta: {deltas['avg_latency_ms_delta']:+.2f} ms",
            "",
            "## Diagnostic Signal: Answerable vs. Unanswerable Top Score",
            "",
        ]
    )

    for name, s in strategies.items():
        lines.append(
            f"- `{name}`: avg top score answerable={s['avg_top_score_answerable']:.4f} "
            f"vs unanswerable={s['avg_top_score_unanswerable']:.4f}"
        )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PRO-RAG Phase 1 retrieval evaluation.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "tests" / "evaluation" / "dataset.json",
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument("--k", type=int, default=4, help="Top-K cutoff for metrics.")
    parser.add_argument(
        "--include-llm-stages",
        action="store_true",
        help="Also evaluate full LLM query expansion + reranking pipeline.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to save the Markdown report.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    load_dotenv(base_dir / ".env")

    from rag_pipeline import AdvancedRAG

    rag = AdvancedRAG(
        pdf_path=base_dir / "documents" / "sample.pdf",
        db_path=base_dir / "chroma_db",
        collection_name="advanced_rag",
        rebuild_index=False,
    )
    cases = load_evaluation_dataset(args.dataset)
    comparison = compare_retrievers(
        rag,
        cases,
        k=args.k,
        include_llm_stages=args.include_llm_stages,
    )
    report = format_evaluation_report(comparison)
    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
        print(f"\nSaved report to {args.output}")


if __name__ == "__main__":
    main()

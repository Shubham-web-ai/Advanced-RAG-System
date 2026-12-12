"""LLM-based listwise document reranking preserving score and citation provenance."""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence

from retrieval.query_rewriting import invoke_llm_text
from retrieval.retrieval_scores import ScoredDocument


def rerank_documents(
    llm: Any,
    question: str,
    documents: Sequence[ScoredDocument],
    top_k: Optional[int] = None,
) -> List[ScoredDocument]:
    """Rerank candidate ScoredDocuments using an LLM while preserving metadata & scores."""
    candidates = list(documents)
    if not candidates:
        return []

    if len(candidates) == 1:
        single = candidates[0]
        breakdown = dict(single.score_breakdown)
        breakdown["rerank"] = {"rerank_rank": 1, "previous_rank": single.rank}
        reranked_single = ScoredDocument(
            document=single.document,
            chunk_id=single.chunk_id,
            document_id=single.document_id,
            raw_score=single.raw_score,
            normalized_score=single.normalized_score,
            score_type=single.score_type,
            distance_metric=single.distance_metric,
            rank=1,
            metadata=single.metadata,
            score_breakdown=breakdown,
        )
        return [reranked_single][:top_k] if top_k is not None else [reranked_single]

    numbered_docs = [
        f"[{idx}] {item.document.page_content[:1200]}"
        for idx, item in enumerate(candidates, start=1)
    ]

    prompt = f"""
You are a document relevance ranker.
Rank the document numbers by how useful they are for answering
the original question. Most relevant first.
Use only the supplied documents. Do not invent document numbers.
Return ONLY a comma-separated list of document numbers.

Question:
{question}

Documents:
{chr(10).join(numbered_docs)}
"""
    response = invoke_llm_text(llm, prompt)
    numbers = [int(n) for n in re.findall(r"\b\d+\b", response)]

    ordered_indices: List[int] = []
    used = set()
    for number in numbers:
        index = number - 1
        if 0 <= index < len(candidates) and index not in used:
            ordered_indices.append(index)
            used.add(index)

    # Keep any candidates the LLM omitted, preserving their RRF order.
    ordered_indices.extend(i for i in range(len(candidates)) if i not in used)

    reranked: List[ScoredDocument] = []
    for new_rank, orig_idx in enumerate(ordered_indices, start=1):
        item = candidates[orig_idx]
        breakdown = dict(item.score_breakdown)
        breakdown["rerank"] = {
            "rerank_rank": new_rank,
            "previous_rank": item.rank,
        }
        reranked.append(
            ScoredDocument(
                document=item.document,
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                raw_score=item.raw_score,
                normalized_score=item.normalized_score,
                score_type=item.score_type,
                distance_metric=item.distance_metric,
                rank=new_rank,
                metadata=item.metadata,
                score_breakdown=breakdown,
            )
        )

    if top_k is not None:
        return reranked[:top_k]
    return reranked

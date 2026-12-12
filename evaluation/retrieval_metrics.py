"""Deterministic retrieval metrics (Precision@K, Recall@K, MRR, Context Relevance)."""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, List, Optional, Sequence

from retrieval.retrieval_scores import ScoredDocument


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _lexical_overlap(query: str, text: str) -> float:
    q_tokens = set(re.findall(r"\b[\w'-]+\b", query.lower()))
    t_tokens = set(re.findall(r"\b[\w'-]+\b", text.lower()))
    if not q_tokens or not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


def extract_candidate_id_sets(item: ScoredDocument) -> set[str]:
    """Collect matching chunk/document identifiers for ground-truth comparison."""
    ids = set()
    if item.chunk_id:
        ids.add(str(item.chunk_id))
    doc_obj_id = getattr(item.document, "id", None)
    if doc_obj_id:
        ids.add(str(doc_obj_id))
    meta_chunk_id = item.metadata.get("chunk_id")
    if meta_chunk_id:
        ids.add(str(meta_chunk_id))
    if item.document_id:
        ids.add(str(item.document_id))
    return ids


def match_retrieved_to_expected(
    retrieved_docs: Sequence[ScoredDocument],
    expected_ids: Sequence[str],
) -> List[bool]:
    """Return boolean relevance flags for each retrieved document in rank order."""
    expected_set = set(expected_ids)
    return [
        bool(extract_candidate_id_sets(item) & expected_set)
        for item in retrieved_docs
    ]


def precision_at_k(relevance_flags: Sequence[bool], k: int) -> float:
    """Fraction of top-K retrieved documents that are relevant."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}.")
    top_k = list(relevance_flags)[:k]
    if not top_k:
        return 0.0
    return sum(1 for hit in top_k if hit) / len(top_k)


def recall_at_k(
    retrieved_docs: Sequence[ScoredDocument],
    expected_ids: Sequence[str],
    k: int,
) -> float:
    """Fraction of expected relevant IDs recovered within the top-K results."""
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}.")
    if not expected_ids:
        return 0.0
    expected_set = set(expected_ids)
    found = set()
    for item in list(retrieved_docs)[:k]:
        found.update(extract_candidate_id_sets(item) & expected_set)
    return len(found) / len(expected_set)


def reciprocal_rank(relevance_flags: Sequence[bool]) -> float:
    """1 / rank of the first relevant document (1-based), or 0.0 if none."""
    for idx, hit in enumerate(relevance_flags, start=1):
        if hit:
            return 1.0 / idx
    return 0.0


def mean_reciprocal_rank(rr_values: Iterable[float]) -> float:
    """Mean Reciprocal Rank across evaluated queries."""
    vals = list(rr_values)
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def compute_context_relevance(
    question: str,
    retrieved_docs: Sequence[ScoredDocument],
    embeddings: Optional[Any] = None,
) -> float:
    """Measure average query-to-context relevance independently of answer generation.

    Uses embedding cosine similarity when an embedding model is provided, and
    falls back to lexical overlap + normalized retrieval score otherwise.
    """
    if not retrieved_docs:
        return 0.0

    texts = [item.document.page_content for item in retrieved_docs]
    if embeddings is not None:
        try:
            q_vec = embeddings.embed_query(question)
            d_vecs = embeddings.embed_documents(texts)
            sims = [_cosine_similarity(q_vec, d_vec) for d_vec in d_vecs]
            return sum(sims) / len(sims)
        except Exception:
            pass

    scores = [
        0.5 * _lexical_overlap(question, item.document.page_content)
        + 0.5 * max(0.0, min(1.0, item.normalized_score))
        for item in retrieved_docs
    ]
    return sum(scores) / len(scores)

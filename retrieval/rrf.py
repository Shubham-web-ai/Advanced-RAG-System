"""Reciprocal Rank Fusion (RRF) preserving document IDs, metadata, and score lineage."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Union

from langchain_core.documents import Document

from retrieval.retrieval_scores import ScoredDocument

ResultItem = Union[ScoredDocument, Document]


def _stable_item_key(item: ResultItem) -> tuple:
    if isinstance(item, ScoredDocument):
        doc = item.document
        chunk_id = item.chunk_id or getattr(doc, "id", None) or doc.metadata.get("chunk_id")
    else:
        doc = item
        chunk_id = getattr(doc, "id", None) or doc.metadata.get("chunk_id")

    if chunk_id:
        return ("chunk_id", str(chunk_id))

    page_val = doc.metadata.get("page_number", doc.metadata.get("page", ""))
    return (
        "content",
        str(doc.metadata.get("source", "")),
        str(page_val),
        doc.page_content.strip(),
    )


def _to_scored(item: ResultItem, rank: int) -> ScoredDocument:
    if isinstance(item, ScoredDocument):
        return item
    meta = dict(item.metadata or {})
    return ScoredDocument(
        document=item,
        chunk_id=str(getattr(item, "id", None) or meta.get("chunk_id") or ""),
        document_id=str(meta.get("document_id") or ""),
        raw_score=0.0,
        normalized_score=0.0,
        score_type="unscored",
        rank=rank,
        metadata=meta,
    )


def _merge_breakdowns(target: Dict[str, Any], incoming: Dict[str, Any]) -> None:
    for channel, stats in incoming.items():
        if channel not in target:
            target[channel] = dict(stats)
            continue
        # Keep the higher normalized_score (or lower rank) across expanded queries.
        existing_norm = target[channel].get("normalized_score", 0.0)
        incoming_norm = stats.get("normalized_score", 0.0)
        if incoming_norm > existing_norm:
            target[channel] = dict(stats)


def reciprocal_rank_fusion(
    result_lists: Iterable[Iterable[ResultItem]],
    rrf_k: int = 60,
    top_k: Optional[int] = None,
) -> List[ScoredDocument]:
    """Fuse multiple ranked lists via Reciprocal Rank Fusion while preserving scores."""
    materialized_lists = [list(docs) for docs in result_lists]
    non_empty_lists = sum(1 for docs in materialized_lists if docs)
    fused: Dict[tuple, Dict[str, Any]] = {}

    for docs in materialized_lists:
        seen_in_list = set()

        for rank_idx, raw_item in enumerate(docs):
            key = _stable_item_key(raw_item)
            if key in seen_in_list:
                # A duplicate inside one ranked list gets only one vote.
                continue
            seen_in_list.add(key)

            scored = _to_scored(raw_item, rank=rank_idx + 1)
            contribution = 1.0 / (rrf_k + rank_idx + 1)

            if key not in fused:
                fused[key] = {
                    "rrf_score": 0.0,
                    "scored": scored,
                    "breakdown": {},
                    "votes": 0,
                }

            fused[key]["rrf_score"] += contribution
            fused[key]["votes"] += 1
            _merge_breakdowns(fused[key]["breakdown"], scored.score_breakdown)

    if not fused:
        return []

    ordered = sorted(fused.values(), key=lambda entry: entry["rrf_score"], reverse=True)
    # Normalize against the theoretical maximum RRF score across active lists
    # (a document ranked #1 in every non-empty list achieves 1.0).
    theoretical_max_rrf = (non_empty_lists / (rrf_k + 1.0)) if non_empty_lists > 0 else 0.0

    results: List[ScoredDocument] = []
    for final_rank, entry in enumerate(ordered, start=1):
        base: ScoredDocument = entry["scored"]
        rrf_score = float(entry["rrf_score"])
        norm_rrf = min(1.0, rrf_score / theoretical_max_rrf) if theoretical_max_rrf > 0.0 else 0.0
        breakdown = dict(entry["breakdown"])
        breakdown["rrf"] = {
            "raw_score": rrf_score,
            "normalized_score": norm_rrf,
            "rank": final_rank,
            "votes": entry["votes"],
        }
        results.append(
            ScoredDocument(
                document=base.document,
                chunk_id=base.chunk_id,
                document_id=base.document_id,
                raw_score=rrf_score,
                normalized_score=norm_rrf,
                score_type="rrf",
                distance_metric=None,
                rank=final_rank,
                metadata=base.metadata,
                score_breakdown=breakdown,
            )
        )

    if top_k is not None:
        return results[:top_k]
    return results

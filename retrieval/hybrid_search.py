"""Hybrid search combining ChromaDB vector similarity and BM25 keyword search."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from retrieval.metadata_filter import matches_metadata, to_chroma_where, validate_metadata_filters
from retrieval.retrieval_scores import (
    ScoreConfig,
    ScoredDocument,
    detect_chroma_distance_metric,
    normalize_bm25_score,
    normalize_distance_score,
)


def tokenize_text(text: str) -> List[str]:
    """Tokenize text consistently for BM25 indexing and querying."""
    return re.findall(r"\b[\w'-]+\b", text.lower())


class BM25Index:
    """In-memory BM25 keyword index preserving chunk IDs and metadata filtering."""

    def __init__(self, documents: List[Document]) -> None:
        self.documents: List[Document] = [
            doc for doc in documents if doc.page_content and doc.page_content.strip()
        ]
        if not self.documents:
            raise ValueError("Cannot build BM25Index from empty document corpus.")
        tokenized_corpus = [tokenize_text(doc.page_content) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        k: int = 4,
        filters: Optional[Dict[str, Any]] = None,
        score_config: Optional[ScoreConfig] = None,
    ) -> List[ScoredDocument]:
        """Run BM25 search with optional metadata filters and score tracking."""
        if k < 1:
            raise ValueError(f"Top-K must be >= 1, got {k}.")

        validated_filters = validate_metadata_filters(filters)
        config = score_config or ScoreConfig()

        tokens = tokenize_text(query)
        if not tokens:
            return []

        raw_scores = self.bm25.get_scores(tokens)
        candidate_indices = [
            idx
            for idx, score in enumerate(raw_scores)
            if score > 0 and matches_metadata(self.documents[idx].metadata, validated_filters)
        ]
        if not candidate_indices:
            return []

        candidate_indices.sort(key=lambda idx: raw_scores[idx], reverse=True)
        top_indices = candidate_indices[:k]
        max_raw = float(raw_scores[top_indices[0]]) if top_indices else 0.0

        results: List[ScoredDocument] = []
        for rank, idx in enumerate(top_indices, start=1):
            doc = self.documents[idx]
            raw_score = float(raw_scores[idx])
            norm_score = normalize_bm25_score(
                raw_score,
                max_score=max_raw,
                mode=config.bm25_normalization,
            )
            meta = dict(doc.metadata or {})
            chunk_id = str(meta.get("chunk_id") or getattr(doc, "id", "") or "")
            document_id = str(meta.get("document_id") or "")
            results.append(
                ScoredDocument(
                    document=doc,
                    chunk_id=chunk_id,
                    document_id=document_id,
                    raw_score=raw_score,
                    normalized_score=norm_score,
                    score_type="bm25",
                    distance_metric=None,
                    rank=rank,
                    metadata=meta,
                    score_breakdown={
                        "bm25": {
                            "raw_score": raw_score,
                            "normalized_score": norm_score,
                            "rank": rank,
                        }
                    },
                )
            )
        return results


def vector_search_with_scores(
    vectorstore: Any,
    query: str,
    k: int = 4,
    filters: Optional[Dict[str, Any]] = None,
    score_config: Optional[ScoreConfig] = None,
) -> List[ScoredDocument]:
    """Query ChromaDB with similarity_search_with_score and optional metadata filters."""
    if k < 1:
        raise ValueError(f"Top-K must be >= 1, got {k}.")

    where_clause = to_chroma_where(filters)
    detected_metric = detect_chroma_distance_metric(vectorstore)
    config = score_config or ScoreConfig(distance_metric=detected_metric)

    try:
        if where_clause is not None:
            raw_results = vectorstore.similarity_search_with_score(
                query,
                k=k,
                filter=where_clause,
            )
        else:
            raw_results = vectorstore.similarity_search_with_score(query, k=k)
    except Exception as exc:
        # Chroma raises if fewer than k docs match or collection has 0 docs.
        if "nothing found" in str(exc).lower() or "number of requested results" in str(exc).lower():
            return []
        raise

    scored_docs: List[ScoredDocument] = []
    for rank, (doc, raw_distance) in enumerate(raw_results, start=1):
        meta = dict(doc.metadata or {})
        raw_val = float(raw_distance)
        norm_val = normalize_distance_score(
            raw_val,
            distance_metric=config.distance_metric,
            l2_normalization=config.l2_normalization,
        )
        chunk_id = str(getattr(doc, "id", None) or meta.get("chunk_id") or "")
        document_id = str(meta.get("document_id") or "")
        scored_docs.append(
            ScoredDocument(
                document=doc,
                chunk_id=chunk_id,
                document_id=document_id,
                raw_score=raw_val,
                normalized_score=norm_val,
                score_type="vector",
                distance_metric=config.distance_metric,
                rank=rank,
                metadata=meta,
                score_breakdown={
                    "vector": {
                        "raw_distance": raw_val,
                        "normalized_score": norm_val,
                        "distance_metric": config.distance_metric,
                        "rank": rank,
                    }
                },
            )
        )
    return scored_docs


def bm25_search_with_scores(
    bm25_index: BM25Index,
    query: str,
    k: int = 4,
    filters: Optional[Dict[str, Any]] = None,
    score_config: Optional[ScoreConfig] = None,
) -> List[ScoredDocument]:
    """Run keyword retrieval via BM25Index with validated filters and scores."""
    return bm25_index.search(query=query, k=k, filters=filters, score_config=score_config)


def hybrid_search(
    vectorstore: Any,
    bm25_index: BM25Index,
    query: str,
    k: int = 4,
    filters: Optional[Dict[str, Any]] = None,
    score_config: Optional[ScoreConfig] = None,
) -> Tuple[List[ScoredDocument], List[ScoredDocument]]:
    """Execute vector and BM25 searches for a query with shared Top-K and filters."""
    validated_filters = validate_metadata_filters(filters)
    vector_results = vector_search_with_scores(
        vectorstore=vectorstore,
        query=query,
        k=k,
        filters=validated_filters,
        score_config=score_config,
    )
    bm25_results = bm25_search_with_scores(
        bm25_index=bm25_index,
        query=query,
        k=k,
        filters=validated_filters,
        score_config=score_config,
    )
    return vector_results, bm25_results

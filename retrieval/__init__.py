"""Modular retrieval components for PRO-RAG."""

from retrieval.citations import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    Citation,
    build_citations,
    extract_cited_source_ids,
    format_citations,
    generate_grounded_answer,
)
from retrieval.compression import compress_document, compress_documents
from retrieval.decomposition import generate_sub_questions
from retrieval.hybrid_search import (
    BM25Index,
    bm25_search_with_scores,
    hybrid_search,
    vector_search_with_scores,
)
from retrieval.hyde import generate_hypothetical_document
from retrieval.metadata_filter import (
    ALLOWED_METADATA_FIELDS,
    MetadataFilterError,
    build_chunk_metadata,
    matches_metadata,
    normalize_existing_metadata,
    to_chroma_where,
    validate_metadata_filters,
)
from retrieval.multi_query import generate_multi_queries
from retrieval.query_rewriting import (
    clean_query_lines,
    deduplicate_queries,
    invoke_llm_text,
)
from retrieval.reranking import rerank_documents
from retrieval.retrieval_scores import (
    ScoreConfig,
    ScoredDocument,
    detect_chroma_distance_metric,
    format_debug_scores,
    normalize_bm25_score,
    normalize_distance_score,
)
from retrieval.rrf import reciprocal_rank_fusion
from retrieval.step_back import generate_step_back_query

__all__ = [
    "ALLOWED_METADATA_FIELDS",
    "BM25Index",
    "Citation",
    "INSUFFICIENT_EVIDENCE_MESSAGE",
    "MetadataFilterError",
    "ScoreConfig",
    "ScoredDocument",
    "bm25_search_with_scores",
    "build_chunk_metadata",
    "build_citations",
    "clean_query_lines",
    "compress_document",
    "compress_documents",
    "deduplicate_queries",
    "detect_chroma_distance_metric",
    "extract_cited_source_ids",
    "format_citations",
    "format_debug_scores",
    "generate_grounded_answer",
    "generate_hypothetical_document",
    "generate_multi_queries",
    "generate_step_back_query",
    "generate_sub_questions",
    "hybrid_search",
    "invoke_llm_text",
    "matches_metadata",
    "normalize_bm25_score",
    "normalize_distance_score",
    "normalize_existing_metadata",
    "reciprocal_rank_fusion",
    "rerank_documents",
    "to_chroma_where",
    "validate_metadata_filters",
    "vector_search_with_scores",
]

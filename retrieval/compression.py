"""Contextual compression preserving chunk IDs, metadata, and score lineage."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

from langchain_core.documents import Document

from retrieval.query_rewriting import invoke_llm_text
from retrieval.retrieval_scores import ScoredDocument

CompressibleItem = Union[ScoredDocument, Document]


def compress_document(
    llm: Any,
    question: str,
    item: CompressibleItem,
) -> Optional[ScoredDocument]:
    """Extract only relevant passages from a chunk while preserving source metadata."""
    if isinstance(item, ScoredDocument):
        doc = item.document
        scored_base = item
    else:
        doc = item
        scored_base = None

    prompt = f"""
Extract only sentences or short passages from the source text
that are directly useful for answering the question.

Important:
- Do not add facts.
- Do not paraphrase or invent information.
- Preserve the original wording as much as possible.
- If nothing is relevant, return exactly: NOT_RELEVANT

Question:
{question}

Source text:
{doc.page_content}

Relevant extracted text:
"""
    compressed = invoke_llm_text(llm, prompt)
    if not compressed or "NOT_RELEVANT" in compressed.upper():
        return None

    preserved_metadata = dict(scored_base.metadata if scored_base else (doc.metadata or {}))
    preserved_metadata["supporting_excerpt"] = compressed
    preserved_metadata.setdefault("original_text", doc.page_content)

    compressed_doc = Document(
        id=getattr(doc, "id", None) or preserved_metadata.get("chunk_id"),
        page_content=compressed,
        metadata=preserved_metadata,
    )

    if scored_base is not None:
        return ScoredDocument(
            document=compressed_doc,
            chunk_id=scored_base.chunk_id,
            document_id=scored_base.document_id,
            raw_score=scored_base.raw_score,
            normalized_score=scored_base.normalized_score,
            score_type=scored_base.score_type,
            distance_metric=scored_base.distance_metric,
            rank=scored_base.rank,
            metadata=preserved_metadata,
            score_breakdown=dict(scored_base.score_breakdown),
        )

    return ScoredDocument(
        document=compressed_doc,
        chunk_id=str(getattr(doc, "id", None) or preserved_metadata.get("chunk_id") or ""),
        document_id=str(preserved_metadata.get("document_id") or ""),
        raw_score=0.0,
        normalized_score=0.0,
        score_type="compressed",
        rank=1,
        metadata=preserved_metadata,
    )


def compress_documents(
    llm: Any,
    question: str,
    items: Sequence[CompressibleItem],
) -> Tuple[List[ScoredDocument], int]:
    """Compress a sequence of retrieved documents and count rejected chunks."""
    compressed_items: List[ScoredDocument] = []
    rejected_count = 0
    for item in items:
        compressed = compress_document(llm, question, item)
        if compressed is None:
            rejected_count += 1
        else:
            compressed_items.append(compressed)
    return compressed_items, rejected_count

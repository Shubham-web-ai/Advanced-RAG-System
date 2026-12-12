"""Source attribution, citation extraction, and grounded answer generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from langchain_core.documents import Document

from retrieval.query_rewriting import invoke_llm_text
from retrieval.retrieval_scores import ScoredDocument

INSUFFICIENT_EVIDENCE_MESSAGE = "Information not found in the provided document."

ContextItem = Union[ScoredDocument, Document]


@dataclass(frozen=True)
class Citation:
    """Verified citation referencing a retrieved and preserved document chunk."""

    source_id: int
    document_name: str
    source: str
    document_id: str
    page_number: Optional[int]
    chunk_id: str
    excerpt: str
    raw_score: Optional[float] = None
    normalized_score: Optional[float] = None
    score_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "document_name": self.document_name,
            "source": self.source,
            "document_id": self.document_id,
            "page_number": self.page_number,
            "page": self.page_number,
            "chunk_id": self.chunk_id,
            "excerpt": self.excerpt,
            "raw_score": self.raw_score,
            "normalized_score": self.normalized_score,
            "score_type": self.score_type,
        }


def _unwrap_context_item(item: ContextItem) -> Tuple[Document, Optional[ScoredDocument]]:
    if isinstance(item, ScoredDocument):
        return item.document, item
    return item, None


def _resolve_page_number(metadata: Dict[str, Any]) -> Optional[int]:
    if metadata.get("page_number") is not None:
        try:
            return int(metadata["page_number"])
        except (TypeError, ValueError):
            pass
    if metadata.get("page") is not None:
        try:
            return int(metadata["page"]) + 1
        except (TypeError, ValueError):
            pass
    return None


def _make_excerpt(text: str, max_chars: int = 280) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def extract_cited_source_ids(answer_text: str, max_source_id: int) -> List[int]:
    """Extract valid 1-based [Source N] citations referenced in the answer."""
    cited: List[int] = []
    seen = set()
    # Matches [Source 1] or [Source 1, 2] or [Source 1, Source 2].
    for match in re.finditer(r"\[([^\]]*Source[^\]]*)\]", answer_text, flags=re.IGNORECASE):
        bracket_content = match.group(1)
        for num_str in re.findall(r"\b(\d+)\b", bracket_content):
            num = int(num_str)
            if 1 <= num <= max_source_id and num not in seen:
                cited.append(num)
                seen.add(num)
    return cited


def strip_invalid_citations(answer_text: str, max_source_id: int) -> str:
    """Remove any hallucinated citation numbers outside 1..max_source_id."""

    def _replace(match: re.Match) -> str:
        content = match.group(1)
        nums = [int(n) for n in re.findall(r"\b\d+\b", content)]
        valid = [n for n in nums if 1 <= n <= max_source_id]
        if not valid:
            return ""
        return ", ".join(f"[Source {n}]" for n in dict.fromkeys(valid))

    cleaned = re.sub(
        r"\[([^\]]*Source[^\]]*)\]",
        _replace,
        answer_text,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def build_citations(
    context_items: Sequence[ContextItem],
    cited_ids: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    """Build verified citation dictionaries strictly from retrieved context items."""
    if not context_items:
        return []

    target_indices = (
        [idx for idx in cited_ids if 1 <= idx <= len(context_items)]
        if cited_ids is not None
        else list(range(1, len(context_items) + 1))
    )

    citations: List[Dict[str, Any]] = []
    for index in target_indices:
        doc, scored = _unwrap_context_item(context_items[index - 1])
        meta = dict(scored.metadata if scored else (doc.metadata or {}))
        source = str(meta.get("source") or "Unknown source")
        filename = str(
            meta.get("filename")
            or (Path(source).name if source != "Unknown source" else "Unknown document")
        )
        document_id = str(meta.get("document_id") or "")
        page_number = _resolve_page_number(meta)
        chunk_id = str(
            (scored.chunk_id if scored else None)
            or meta.get("chunk_id")
            or getattr(doc, "id", None)
            or f"chunk_{index}"
        )
        excerpt_text = str(meta.get("supporting_excerpt") or doc.page_content)

        citation = Citation(
            source_id=index,
            document_name=filename,
            source=source,
            document_id=document_id,
            page_number=page_number,
            chunk_id=chunk_id,
            excerpt=_make_excerpt(excerpt_text),
            raw_score=round(scored.raw_score, 6) if scored else None,
            normalized_score=round(scored.normalized_score, 6) if scored else None,
            score_type=scored.score_type if scored else None,
        )
        citations.append(citation.to_dict())
    return citations


def _indicates_insufficient_evidence(answer_text: str) -> bool:
    lowered = answer_text.lower()
    return (
        "information not found in the provided document" in lowered
        or "insufficient evidence" in lowered
        or "not mentioned in the provided" in lowered
    )


def build_context_block(context_items: Sequence[ContextItem]) -> str:
    """Build the exact context block passed to the answering LLM.

    The same function is used for generation and for the retrieval inspector so
    the UI can display the real final context instead of a reconstruction.
    """
    context_parts: List[str] = []
    for index, item in enumerate(context_items, start=1):
        doc, scored = _unwrap_context_item(item)
        meta = dict(scored.metadata if scored else (doc.metadata or {}))
        filename = str(meta.get("filename") or meta.get("source") or "Unknown source")
        page_number = _resolve_page_number(meta)
        page_label = str(page_number) if page_number is not None else "Unknown"
        chunk_id = str(
            (scored.chunk_id if scored else None)
            or meta.get("chunk_id")
            or f"chunk_{index}"
        )
        context_parts.append(
            f"[Source {index} | {filename} | page {page_label} | chunk {chunk_id}]\n"
            f"{doc.page_content}"
        )
    return "\n\n".join(context_parts)


def generate_grounded_answer(
    llm: Any,
    question: str,
    context_items: Sequence[ContextItem],
) -> Tuple[str, List[Dict[str, Any]], bool]:
    """Generate a grounded answer with verified citations from retrieved chunks.

    Returns `(answer, sources, has_sufficient_evidence)`.
    """
    if not context_items:
        return (
            f"{INSUFFICIENT_EVIDENCE_MESSAGE} No supporting chunks were retrieved.",
            [],
            False,
        )

    context = build_context_block(context_items)

    prompt = f"""
You are a careful document question-answering assistant.

Answer the original question using ONLY the context below.
If information is missing or the context does not support an answer, clearly say:
"{INSUFFICIENT_EVIDENCE_MESSAGE}"

Rules:
- Answer every part that the context supports.
- Do not use outside knowledge.
- Do not guess or fabricate details.
- Cite supporting claims inline using [Source N] (for example [Source 1] or [Source 1][Source 2]).
- Only cite source numbers present in the Context above.
- If only part of the question is supported, answer that part and explicitly identify what is missing.

Context:
{context}

Original question:
{question}

Answer:
"""
    raw_answer = invoke_llm_text(llm, prompt)
    cleaned_answer = strip_invalid_citations(raw_answer, max_source_id=len(context_items))
    cited_ids = extract_cited_source_ids(cleaned_answer, max_source_id=len(context_items))

    if _indicates_insufficient_evidence(cleaned_answer) and not cited_ids:
        return cleaned_answer, [], False

    if cited_ids:
        sources = build_citations(context_items, cited_ids=cited_ids)
        return cleaned_answer, sources, True

    # If the model answered cleanly without explicit [Source N] markers, attribute
    # only to the retrieved context items that produced the answer.
    sources = build_citations(context_items)
    return cleaned_answer, sources, True


def format_citations(sources: Sequence[Dict[str, Any]]) -> str:
    """Format verified source citations for CLI or debug display."""
    if not sources:
        return "No supporting sources cited (insufficient evidence)."

    lines: List[str] = []
    for src in sources:
        page_str = f"page {src['page_number']}" if src.get("page_number") is not None else "page N/A"
        lines.append(
            f"[Source {src['source_id']}] {src.get('document_name', src.get('source'))} | "
            f"{page_str} | chunk {src.get('chunk_id')}\n"
            f"    Excerpt: \"{src.get('excerpt', '')}\""
        )
    return "\n".join(lines)

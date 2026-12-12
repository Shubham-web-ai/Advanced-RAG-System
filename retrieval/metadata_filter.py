"""Metadata schema enrichment, validation, and filtering for PRO-RAG."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple
import uuid

from langchain_core.documents import Document

REQUIRED_METADATA_FIELDS = (
    "document_id",
    "source",
    "filename",
    "page_number",
    "chunk_id",
    "category",
    "created_at",
)

ALLOWED_METADATA_FIELDS = set(REQUIRED_METADATA_FIELDS) | {"page", "page_label"}

STRING_METADATA_FIELDS = {
    "document_id",
    "source",
    "filename",
    "chunk_id",
    "category",
    "created_at",
    "page_label",
}
INT_METADATA_FIELDS = {"page_number", "page"}
COMPARISON_OPERATORS = {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"}
LOGICAL_OPERATORS = {"$and", "$or"}


class MetadataFilterError(ValueError):
    """Raised when a metadata filter specification is invalid."""


def derive_document_id(source_path: str | Path) -> str:
    """Derive a clean, deterministic document_id from a file path."""
    stem = Path(source_path).stem.lower()
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "document"


def _extract_page_number(metadata: Dict[str, Any]) -> Optional[int]:
    if "page_number" in metadata and metadata["page_number"] is not None:
        try:
            page_num = int(metadata["page_number"])
            if page_num >= 1:
                return page_num
        except (TypeError, ValueError):
            pass

    if "page" in metadata and metadata["page"] is not None:
        try:
            return int(metadata["page"]) + 1
        except (TypeError, ValueError):
            pass

    if "page_label" in metadata and metadata["page_label"] is not None:
        try:
            page_num = int(str(metadata["page_label"]).strip())
            if page_num >= 1:
                return page_num
        except (TypeError, ValueError):
            pass

    return None


def build_chunk_metadata(
    base_metadata: Optional[Dict[str, Any]],
    source_path: str | Path,
    chunk_index: int,
    *,
    document_id: Optional[str] = None,
    category: str = "general",
    created_at: Optional[str] = None,
    chunk_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build standardized metadata containing all required Phase 1 fields."""
    meta = dict(base_metadata or {})
    resolved_source = str(meta.get("source") or source_path)
    filename = str(meta.get("filename") or Path(resolved_source).name)
    resolved_doc_id = str(
        meta.get("document_id") or document_id or derive_document_id(filename)
    )
    page_number = _extract_page_number(meta)
    resolved_category = str(meta.get("category") or category)
    resolved_created_at = str(
        meta.get("created_at") or created_at or datetime.now(timezone.utc).isoformat()
    )

    page_token = f"p{page_number}" if page_number is not None else "p0"
    resolved_chunk_id = str(
        chunk_id
        or meta.get("chunk_id")
        or f"{resolved_doc_id}_{page_token}_c{chunk_index}"
    )

    meta["document_id"] = resolved_doc_id
    meta["source"] = resolved_source
    meta["filename"] = filename
    if page_number is not None:
        meta["page_number"] = page_number
        if "page" not in meta:
            meta["page"] = page_number - 1
    meta["chunk_id"] = resolved_chunk_id
    meta["category"] = resolved_category
    meta["created_at"] = resolved_created_at
    return meta


def generate_deterministic_chunk_uuid(document_id: str, chunk_id: str) -> str:
    """Create a deterministic UUID string for repeatable ChromaDB chunk IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"pro-rag:{document_id}:{chunk_id}"))


def normalize_existing_metadata(
    ids: List[str],
    metadatas: List[Optional[Dict[str, Any]]],
    default_source: str | Path,
    default_category: str = "general",
) -> Tuple[List[Dict[str, Any]], bool]:
    """Ensure existing stored Chroma metadata contains all required fields.

    Returns the normalized metadata list and whether any entry was updated.
    """
    updated_metadatas: List[Dict[str, Any]] = []
    changed = False
    now_iso = datetime.now(timezone.utc).isoformat()

    for idx, raw_meta in enumerate(metadatas):
        meta = dict(raw_meta or {})
        missing = any(field not in meta or meta[field] is None for field in REQUIRED_METADATA_FIELDS)
        if missing:
            changed = True
        chunk_uuid = ids[idx] if idx < len(ids) else None
        source = str(meta.get("source") or default_source)
        normalized = build_chunk_metadata(
            meta,
            source_path=source,
            chunk_index=idx,
            category=str(meta.get("category") or default_category),
            created_at=str(meta.get("created_at") or now_iso),
            chunk_id=str(meta.get("chunk_id") or chunk_uuid or f"chunk_{idx}"),
        )
        updated_metadatas.append(normalized)

    return updated_metadatas, changed


def _validate_scalar_value(field: str, value: Any) -> None:
    if field in STRING_METADATA_FIELDS:
        if not isinstance(value, str) or not value.strip():
            raise MetadataFilterError(
                f"Filter field '{field}' must be a non-empty string, got {value!r}."
            )
    elif field in INT_METADATA_FIELDS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise MetadataFilterError(
                f"Filter field '{field}' must be an integer, got {value!r}."
            )
        if field == "page_number" and value < 1:
            raise MetadataFilterError(
                f"Filter field 'page_number' must be >= 1, got {value}."
            )
        if field == "page" and value < 0:
            raise MetadataFilterError(
                f"Filter field 'page' must be >= 0, got {value}."
            )


def _validate_condition(field: str, condition: Any) -> Dict[str, Any]:
    if field not in ALLOWED_METADATA_FIELDS:
        raise MetadataFilterError(
            f"Unsupported metadata filter field '{field}'. "
            f"Allowed fields: {sorted(ALLOWED_METADATA_FIELDS)}."
        )

    if isinstance(condition, list):
        if not condition:
            raise MetadataFilterError(f"Filter list for '{field}' cannot be empty.")
        for item in condition:
            _validate_scalar_value(field, item)
        return {field: {"$in": list(condition)}}

    if isinstance(condition, dict):
        if not condition:
            raise MetadataFilterError(f"Filter operator dict for '{field}' cannot be empty.")
        normalized_ops: Dict[str, Any] = {}
        for op, val in condition.items():
            if op not in COMPARISON_OPERATORS:
                raise MetadataFilterError(
                    f"Unsupported operator '{op}' for field '{field}'. "
                    f"Allowed: {sorted(COMPARISON_OPERATORS)}."
                )
            if op in {"$in", "$nin"}:
                if not isinstance(val, (list, tuple)) or not val:
                    raise MetadataFilterError(
                        f"Operator '{op}' for '{field}' requires a non-empty list."
                    )
                for item in val:
                    _validate_scalar_value(field, item)
                normalized_ops[op] = list(val)
            else:
                _validate_scalar_value(field, val)
                normalized_ops[op] = val
        return {field: normalized_ops}

    _validate_scalar_value(field, condition)
    return {field: condition}


def validate_metadata_filters(
    filters: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Validate and normalize optional metadata filters before retrieval.

    Supports single-field equality, list membership (`$in`), comparison dicts,
    multiple fields (implicitly combined with `$and`), and explicit `$and`/`$or`.
    """
    if filters is None:
        return None
    if not isinstance(filters, dict):
        raise MetadataFilterError(
            f"Metadata filters must be a dict or None, got {type(filters).__name__}."
        )
    if not filters:
        return None

    clauses: List[Dict[str, Any]] = []
    for key, value in filters.items():
        if key in LOGICAL_OPERATORS:
            if not isinstance(value, list) or not value:
                raise MetadataFilterError(
                    f"Logical operator '{key}' requires a non-empty list of filter dicts."
                )
            sub_clauses = []
            for sub in value:
                validated_sub = validate_metadata_filters(sub)
                if validated_sub is None:
                    raise MetadataFilterError(
                        f"Logical operator '{key}' cannot contain empty filter dicts."
                    )
                sub_clauses.append(validated_sub)
            clauses.append({key: sub_clauses})
        else:
            clauses.append(_validate_condition(key, value))

    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def to_chroma_where(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Validate filters and return a ChromaDB-compatible `where` clause."""
    return validate_metadata_filters(filters)


def _eval_operator(actual: Any, op: str, expected: Any) -> bool:
    if actual is None:
        return op == "$ne"
    if op == "$eq":
        return actual == expected
    if op == "$ne":
        return actual != expected
    if op == "$in":
        return actual in expected
    if op == "$nin":
        return actual not in expected
    try:
        if op == "$gt":
            return actual > expected
        if op == "$gte":
            return actual >= expected
        if op == "$lt":
            return actual < expected
        if op == "$lte":
            return actual <= expected
    except TypeError:
        return False
    raise MetadataFilterError(f"Unsupported operator '{op}'.")


def _matches_normalized(metadata: Dict[str, Any], clause: Dict[str, Any]) -> bool:
    for key, value in clause.items():
        if key == "$and":
            return all(_matches_normalized(metadata, sub) for sub in value)
        if key == "$or":
            return any(_matches_normalized(metadata, sub) for sub in value)

        actual = metadata.get(key)
        if isinstance(value, dict):
            if not all(_eval_operator(actual, op, expected) for op, expected in value.items()):
                return False
        else:
            if actual != value:
                return False
    return True


def matches_metadata(
    metadata: Optional[Dict[str, Any]],
    filters: Optional[Dict[str, Any]],
) -> bool:
    """Evaluate validated metadata filters against a document's metadata dict."""
    validated = validate_metadata_filters(filters)
    if validated is None:
        return True
    return _matches_normalized(metadata or {}, validated)


def filter_documents_by_metadata(
    documents: Iterable[Document],
    filters: Optional[Dict[str, Any]],
) -> List[Document]:
    """Filter an iterable of LangChain Documents using validated metadata filters."""
    validated = validate_metadata_filters(filters)
    if validated is None:
        return list(documents)
    return [doc for doc in documents if _matches_normalized(doc.metadata or {}, validated)]

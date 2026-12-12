"""Loader and validator for the PRO-RAG retrieval evaluation dataset."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class EvaluationCase:
    """Single retrieval evaluation test case."""

    id: str
    question: str
    answerable: bool
    expected_document_ids: List[str] = field(default_factory=list)
    expected_sources: List[str] = field(default_factory=list)
    expected_pages: List[int] = field(default_factory=list)
    reference_answer: Optional[str] = None
    metadata_filters: Optional[Dict[str, Any]] = None


def load_evaluation_dataset(path: str | Path) -> List[EvaluationCase]:
    """Load and validate retrieval evaluation cases from a JSON file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    with dataset_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)

    raw_cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Evaluation dataset must contain a non-empty 'cases' list.")

    cases: List[EvaluationCase] = []
    for idx, item in enumerate(raw_cases):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset case at index {idx} must be a JSON object.")
        case_id = str(item.get("id") or f"case_{idx + 1}")
        question = str(item.get("question") or "").strip()
        if not question:
            raise ValueError(f"Dataset case '{case_id}' is missing a question.")
        answerable = bool(item.get("answerable", True))
        expected_ids = [str(x) for x in (item.get("expected_document_ids") or [])]
        expected_sources = [str(x) for x in (item.get("expected_sources") or [])]
        expected_pages = [int(x) for x in (item.get("expected_pages") or [])]

        if answerable and not expected_ids:
            raise ValueError(
                f"Answerable case '{case_id}' must specify expected_document_ids."
            )

        cases.append(
            EvaluationCase(
                id=case_id,
                question=question,
                answerable=answerable,
                expected_document_ids=expected_ids,
                expected_sources=expected_sources,
                expected_pages=expected_pages,
                reference_answer=item.get("reference_answer"),
                metadata_filters=item.get("metadata_filters"),
            )
        )
    return cases

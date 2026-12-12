"""Retrieval score tracking and metric-aware normalization for PRO-RAG."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterable, List, Optional

from langchain_core.documents import Document

SUPPORTED_DISTANCE_METRICS = ("l2", "cosine", "ip")
SUPPORTED_L2_NORMALIZATIONS = ("inverse", "exp", "bounded_unit_l2")
SUPPORTED_BM25_NORMALIZATIONS = ("saturating", "max")


@dataclass(frozen=True)
class ScoreConfig:
    """Configuration controlling how raw retrieval scores are normalized."""

    distance_metric: str = "l2"
    l2_normalization: str = "inverse"
    bm25_normalization: str = "saturating"

    def __post_init__(self) -> None:
        metric = self.distance_metric.lower().strip()
        if metric not in SUPPORTED_DISTANCE_METRICS:
            raise ValueError(
                f"Unsupported distance_metric '{self.distance_metric}'. "
                f"Expected one of {SUPPORTED_DISTANCE_METRICS}."
            )
        l2_norm = self.l2_normalization.lower().strip()
        if l2_norm not in SUPPORTED_L2_NORMALIZATIONS:
            raise ValueError(
                f"Unsupported l2_normalization '{self.l2_normalization}'. "
                f"Expected one of {SUPPORTED_L2_NORMALIZATIONS}."
            )
        bm25_norm = self.bm25_normalization.lower().strip()
        if bm25_norm not in SUPPORTED_BM25_NORMALIZATIONS:
            raise ValueError(
                f"Unsupported bm25_normalization '{self.bm25_normalization}'. "
                f"Expected one of {SUPPORTED_BM25_NORMALIZATIONS}."
            )
        object.__setattr__(self, "distance_metric", metric)
        object.__setattr__(self, "l2_normalization", l2_norm)
        object.__setattr__(self, "bm25_normalization", bm25_norm)


def detect_chroma_distance_metric(vectorstore: Any, default: str = "l2") -> str:
    """Inspect a LangChain Chroma vectorstore to infer its configured space."""
    collection = getattr(vectorstore, "_collection", None)
    if collection is None:
        return default

    metadata = getattr(collection, "metadata", None) or {}
    if isinstance(metadata, dict):
        space = metadata.get("hnsw:space")
        if isinstance(space, str) and space.lower() in SUPPORTED_DISTANCE_METRICS:
            return space.lower()

    model = getattr(collection, "_model", None)
    config_json = getattr(model, "configuration_json", None)
    if isinstance(config_json, dict):
        hnsw = config_json.get("hnsw")
        if isinstance(hnsw, dict):
            space = hnsw.get("space")
            if isinstance(space, str) and space.lower() in SUPPORTED_DISTANCE_METRICS:
                return space.lower()

    return default


def normalize_distance_score(
    raw_distance: float,
    distance_metric: str = "l2",
    l2_normalization: str = "inverse",
) -> float:
    """Convert a raw vector distance into a bounded [0.0, 1.0] relevance score.

    Raw ChromaDB distances are never treated as percentages; this returns a
    normalized relevance score in [0.0, 1.0] while callers keep raw_distance
    separately.
    """
    metric = distance_metric.lower().strip()
    distance = float(raw_distance)

    if metric == "l2":
        non_neg = max(0.0, distance)
        mode = l2_normalization.lower().strip()
        if mode == "inverse":
            return 1.0 / (1.0 + non_neg)
        if mode == "exp":
            return math.exp(-non_neg)
        if mode == "bounded_unit_l2":
            # For unit-normalized vectors, squared L2 distance lies in [0, 4].
            return max(0.0, min(1.0, 1.0 - (non_neg / 4.0)))
        raise ValueError(f"Unsupported l2_normalization '{l2_normalization}'.")

    if metric == "cosine":
        # Chroma cosine distance = 1 - cosine_similarity, typically in [0, 2].
        similarity = 1.0 - distance
        return max(0.0, min(1.0, similarity))

    if metric == "ip":
        # Chroma inner-product distance = 1 - dot(u, v).
        return 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, distance))))

    raise ValueError(f"Unsupported distance_metric '{distance_metric}'.")


def normalize_bm25_score(
    raw_score: float,
    max_score: Optional[float] = None,
    mode: str = "saturating",
) -> float:
    """Normalize a non-negative BM25 score into [0.0, 1.0)."""
    score = max(0.0, float(raw_score))
    if score == 0.0:
        return 0.0

    norm_mode = mode.lower().strip()
    if norm_mode == "saturating":
        return score / (score + 1.0)
    if norm_mode == "max":
        if max_score and max_score > 0.0:
            return min(1.0, score / float(max_score))
        return score / (score + 1.0)
    raise ValueError(f"Unsupported bm25_normalization '{mode}'.")


@dataclass
class ScoredDocument:
    """Container preserving document IDs, metadata, raw distances, and normalized scores."""

    document: Document
    chunk_id: str
    document_id: str
    raw_score: float
    normalized_score: float
    score_type: str
    rank: int
    distance_metric: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    score_breakdown: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.metadata:
            self.metadata = dict(self.document.metadata or {})
        else:
            self.metadata = dict(self.metadata)

        if not self.chunk_id:
            self.chunk_id = str(
                self.metadata.get("chunk_id")
                or getattr(self.document, "id", "")
                or ""
            )
        if not self.document_id:
            self.document_id = str(self.metadata.get("document_id") or "")

    def to_dict(self, include_text: bool = False) -> Dict[str, Any]:
        """Serialize score tracking metadata for debugging, evaluation, and UI."""
        payload: Dict[str, Any] = {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.metadata.get("filename"),
            "source": self.metadata.get("source"),
            "page_number": self.metadata.get("page_number"),
            "category": self.metadata.get("category"),
            "created_at": self.metadata.get("created_at"),
            "score_type": self.score_type,
            "distance_metric": self.distance_metric,
            "raw_score": round(float(self.raw_score), 6),
            "normalized_score": round(float(self.normalized_score), 6),
            "score_breakdown": self.score_breakdown,
            "metadata": dict(self.metadata),
        }
        if include_text:
            payload["text"] = self.document.page_content
            payload["excerpt"] = self.document.page_content[:200]
        return payload


def format_debug_scores(
    scored_docs: Iterable[ScoredDocument],
    max_preview: int = 80,
) -> str:
    """Render a human-readable debug table of retrieved chunks and scores."""
    lines: List[str] = []
    for item in scored_docs:
        preview = " ".join(item.document.page_content.split())[:max_preview]
        metric_label = f" metric={item.distance_metric}" if item.distance_metric else ""
        lines.append(
            f"[rank={item.rank}] doc={item.document_id or 'unknown'} "
            f"chunk={item.chunk_id or 'unknown'} "
            f"page={item.metadata.get('page_number', '?')} "
            f"type={item.score_type}{metric_label} "
            f"raw={item.raw_score:.4f} norm={item.normalized_score:.4f} | "
            f"{preview}"
        )
    return "\n".join(lines) if lines else "No documents retrieved."

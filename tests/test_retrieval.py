"""Comprehensive Phase 1 verification tests for PRO-RAG."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any, List

from langchain_core.documents import Document

from evaluation.dataset import load_evaluation_dataset
from evaluation.evaluate import compare_retrievers, format_evaluation_report
from evaluation.retrieval_metrics import (
    compute_context_relevance,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_pipeline import AdvancedRAG
from retrieval.citations import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    build_citations,
    extract_cited_source_ids,
    generate_grounded_answer,
)
from retrieval.compression import compress_document, compress_documents
from retrieval.hybrid_search import BM25Index, hybrid_search
from retrieval.metadata_filter import (
    MetadataFilterError,
    build_chunk_metadata,
    matches_metadata,
    to_chroma_where,
    validate_metadata_filters,
)
from retrieval.multi_query import generate_multi_queries
from retrieval.query_rewriting import detect_query_intent
from retrieval.reranking import rerank_documents
from retrieval.retrieval_scores import (
    ScoreConfig,
    ScoredDocument,
    format_debug_scores,
    normalize_bm25_score,
    normalize_distance_score,
)
from retrieval.rrf import reciprocal_rank_fusion

PROJECT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PDF = PROJECT_DIR / "documents" / "sample.pdf"
CHROMA_DB_DIR = PROJECT_DIR / "chroma_db"
DATASET_PATH = PROJECT_DIR / "tests" / "evaluation" / "dataset.json"


class FakeLLM:
    """Deterministic stub LLM for repeatable unit testing without API calls."""

    def __init__(self, handler) -> None:
        self._handler = handler

    def invoke(self, prompt: str) -> Any:
        return SimpleNamespace(content=self._handler(prompt))


class DeterministicEmbeddings:
    """Lightweight deterministic character-trigram embeddings for isolated DB tests."""

    DIM = 64

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.DIM
        lowered = text.lower()
        for idx in range(max(1, len(lowered) - 2)):
            trigram = lowered[idx : idx + 3]
            bucket = hash(trigram) % self.DIM
            vec[bucket] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class UnitRetrievalTests(unittest.TestCase):
    """Covers score tracking, metadata validation, citations, RRF, reranking, and empty cases."""

    def test_retrieval_score_separation_and_metric_config(self) -> None:
        # Raw ChromaDB L2 distances must never be treated as percentages.
        self.assertAlmostEqual(
            normalize_distance_score(0.0, distance_metric="l2", l2_normalization="inverse"),
            1.0,
        )
        self.assertAlmostEqual(
            normalize_distance_score(1.0, distance_metric="l2", l2_normalization="inverse"),
            0.5,
        )
        self.assertAlmostEqual(
            normalize_distance_score(0.2, distance_metric="cosine"),
            0.8,
        )
        self.assertGreater(
            normalize_distance_score(0.1, distance_metric="ip"),
            normalize_distance_score(1.5, distance_metric="ip"),
        )
        self.assertEqual(normalize_bm25_score(0.0), 0.0)
        self.assertGreater(normalize_bm25_score(10.0), 0.8)

        with self.assertRaises(ValueError):
            ScoreConfig(distance_metric="hamming")

        doc = Document(
            id="c1",
            page_content="RAG retrieves relevant chunks before generating an answer.",
            metadata={"document_id": "sample", "chunk_id": "c1", "page_number": 2},
        )
        scored = ScoredDocument(
            document=doc,
            chunk_id="c1",
            document_id="sample",
            raw_score=0.9367,
            normalized_score=0.5163,
            score_type="vector",
            distance_metric="l2",
            rank=1,
        )
        debug_str = format_debug_scores([scored])
        self.assertIn("rank=1", debug_str)
        self.assertIn("raw=0.9367", debug_str)
        self.assertIn("norm=0.5163", debug_str)
        self.assertNotIn("%", debug_str)

    def test_metadata_filtering_validation_and_matching(self) -> None:
        self.assertIsNone(validate_metadata_filters(None))
        self.assertIsNone(validate_metadata_filters({}))

        single = to_chroma_where({"category": "artificial_intelligence"})
        self.assertEqual(single, {"category": "artificial_intelligence"})

        multi = to_chroma_where({"document_id": "sample", "page_number": 2})
        self.assertEqual(
            multi,
            {"$and": [{"document_id": "sample"}, {"page_number": 2}]},
        )

        sample_meta = build_chunk_metadata(
            {"page": 1, "source": "documents/sample.pdf"},
            source_path="documents/sample.pdf",
            chunk_index=0,
            category="artificial_intelligence",
        )
        self.assertEqual(sample_meta["page_number"], 2)
        self.assertEqual(sample_meta["filename"], "sample.pdf")
        self.assertTrue(matches_metadata(sample_meta, {"document_id": "sample", "page_number": 2}))
        self.assertFalse(matches_metadata(sample_meta, {"page_number": 1}))

        with self.assertRaises(MetadataFilterError):
            validate_metadata_filters({"unknown_field": "abc"})
        with self.assertRaises(MetadataFilterError):
            validate_metadata_filters({"page_number": 0})
        with self.assertRaises(MetadataFilterError):
            validate_metadata_filters({"page_number": "two"})

    def test_multi_query_retrieval_generation(self) -> None:
        llm = FakeLLM(
            lambda _: "1. What is retrieval augmented generation?\n- How does RAG work?\n* Explain RAG architecture"
        )
        queries = generate_multi_queries(llm, "What is RAG?", limit=3)
        self.assertEqual(
            queries,
            [
                "What is retrieval augmented generation?",
                "How does RAG work?",
                "Explain RAG architecture",
            ],
        )

    def test_reranking_and_compression_preserve_citations(self) -> None:
        doc1 = Document(
            id="chunk_1",
            page_content="Artificial Intelligence builds systems for human-like tasks.",
            metadata={
                "document_id": "sample",
                "source": "documents/sample.pdf",
                "filename": "sample.pdf",
                "page_number": 1,
                "chunk_id": "chunk_1",
                "category": "ai",
                "created_at": "2026-12-12T00:00:00Z",
            },
        )
        doc2 = Document(
            id="chunk_2",
            page_content="Top-K means the number of matching chunks requested in retrieval.",
            metadata={
                "document_id": "sample",
                "source": "documents/sample.pdf",
                "filename": "sample.pdf",
                "page_number": 2,
                "chunk_id": "chunk_2",
                "category": "ai",
                "created_at": "2026-12-12T00:00:00Z",
            },
        )
        fused = reciprocal_rank_fusion([[doc1, doc2], [doc2]])
        self.assertEqual(fused[0].chunk_id, "chunk_2")
        self.assertEqual(fused[0].rank, 1)

        rank_llm = FakeLLM(lambda _: "2, 1")
        reranked = rerank_documents(rank_llm, "What is AI?", fused)
        self.assertEqual([item.chunk_id for item in reranked], ["chunk_1", "chunk_2"])
        self.assertEqual(reranked[0].score_breakdown["rerank"]["rerank_rank"], 1)

        comp_llm = FakeLLM(
            lambda prompt: "Artificial Intelligence builds systems for human-like tasks."
            if "Artificial Intelligence" in prompt
            else "NOT_RELEVANT"
        )
        compressed, rejected = compress_documents(comp_llm, "What is AI?", reranked)
        self.assertEqual(rejected, 1)
        self.assertEqual(len(compressed), 1)
        self.assertEqual(compressed[0].chunk_id, "chunk_1")
        self.assertEqual(compressed[0].metadata["page_number"], 1)
        self.assertEqual(compressed[0].metadata["filename"], "sample.pdf")

    def test_source_citations_multiple_and_no_hallucination(self) -> None:
        items = [
            ScoredDocument(
                document=Document(
                    id="c1",
                    page_content="AI performs tasks requiring human intelligence.",
                    metadata={"document_id": "sample", "filename": "sample.pdf", "source": "sample.pdf", "page_number": 1, "chunk_id": "c1"},
                ),
                chunk_id="c1",
                document_id="sample",
                raw_score=0.4,
                normalized_score=0.71,
                score_type="rrf",
                rank=1,
            ),
            ScoredDocument(
                document=Document(
                    id="c2",
                    page_content="ML is a subset of AI trained on examples and data.",
                    metadata={"document_id": "sample", "filename": "sample.pdf", "source": "sample.pdf", "page_number": 1, "chunk_id": "c2"},
                ),
                chunk_id="c2",
                document_id="sample",
                raw_score=0.3,
                normalized_score=0.65,
                score_type="rrf",
                rank=2,
            ),
        ]
        # Answer cites [Source 1], [Source 2], and an invalid hallucinated [Source 99].
        ans_llm = FakeLLM(
            lambda _: "AI performs human-intelligence tasks [Source 1], while ML is a subset trained on data [Source 2] [Source 99]."
        )
        answer, sources, sufficient = generate_grounded_answer(ans_llm, "Difference between AI and ML?", items)
        self.assertTrue(sufficient)
        self.assertNotIn("[Source 99]", answer)
        self.assertEqual([s["source_id"] for s in sources], [1, 2])
        self.assertEqual(sources[0]["chunk_id"], "c1")
        self.assertEqual(sources[1]["chunk_id"], "c2")
        self.assertEqual(sources[0]["page_number"], 1)
        self.assertIn("human intelligence", sources[0]["excerpt"])

        # Empty retrieval results must return insufficient evidence and no citations.
        empty_answer, empty_sources, empty_sufficient = generate_grounded_answer(
            ans_llm, "What is RAG?", []
        )
        self.assertFalse(empty_sufficient)
        self.assertEqual(empty_sources, [])
        self.assertIn(INSUFFICIENT_EVIDENCE_MESSAGE, empty_answer)

    def test_unanswerable_question_and_empty_retrieval_in_pipeline(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            def _stub_llm(prompt: str) -> str:
                if "Generate three alternative search queries" in prompt:
                    return "alt query 1\nalt query 2\nalt query 3"
                if "broader, foundational question" in prompt:
                    return "What are the foundational concepts?"
                if "focused sub-questions" in prompt:
                    return "sub question 1\nsub question 2"
                if "short hypothetical passage" in prompt:
                    return "Artificial intelligence and RAG concepts."
                if "Rank the document numbers" in prompt:
                    return "1, 2, 3, 4"
                if "Extract only sentences" in prompt:
                    if "Artificial Intelligence (AI)" in prompt:
                        return "Artificial Intelligence (AI) is a field of computer science focused on building systems that can perform tasks that normally require human intelligence."
                    return "NOT_RELEVANT"
                return "Artificial Intelligence builds systems for human-intelligence tasks [Source 1]."

            rag = AdvancedRAG(
                pdf_path=SAMPLE_PDF,
                db_path=Path(tmp_dir) / "chroma",
                collection_name="test_isolated",
                rebuild_index=True,
                embeddings=DeterministicEmbeddings(),
                llm=FakeLLM(_stub_llm),
            )

            # 1 & 7. End-to-end answerable question preserves metadata & citations.
            ans_res = rag.ask("What is Artificial Intelligence?")
            self.assertTrue(ans_res["has_sufficient_evidence"])
            self.assertEqual(len(ans_res["sources"]), 1)
            self.assertEqual(ans_res["sources"][0]["document_name"], "sample.pdf")
            self.assertEqual(ans_res["sources"][0]["page_number"], 1)
            self.assertIn("Artificial Intelligence", ans_res["sources"][0]["excerpt"])
            self.assertIn("Multi-Query", ans_res["query_expansions"])

            # 8. Empty retrieval results via metadata filter matching nothing.
            empty_res = rag.ask("What is AI?", filters={"category": "nonexistent_category"})
            self.assertFalse(empty_res["has_sufficient_evidence"])
            self.assertEqual(empty_res["sources"], [])
            self.assertEqual(empty_res["stats"]["selected_documents"], 0)

            # 8b. Empty BM25 search result for out-of-vocabulary query.
            self.assertEqual(rag.bm25_search("xyzzyquuxnonexistenttoken"), [])

            # 9. Unanswerable question rejected at compression without hallucinated sources.
            unans_rag = AdvancedRAG(
                pdf_path=SAMPLE_PDF,
                db_path=Path(tmp_dir) / "chroma",
                collection_name="test_isolated",
                rebuild_index=False,
                embeddings=DeterministicEmbeddings(),
                llm=FakeLLM(
                    lambda prompt: "NOT_RELEVANT"
                    if "Extract only sentences" in prompt
                    else _stub_llm(prompt)
                ),
            )
            unans_res = unans_rag.ask("How much GPU VRAM is needed to train GPT-4?")
            self.assertFalse(unans_res["has_sufficient_evidence"])
            self.assertEqual(unans_res["sources"], [])
            self.assertIn(INSUFFICIENT_EVIDENCE_MESSAGE, unans_res["answer"])

    def test_greeting_and_general_conversation_intent_routing(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            def _intent_stub_llm(prompt: str) -> str:
                if "brief conversational message" in prompt:
                    user_line = [
                        line for line in prompt.splitlines() if line.startswith("User:")
                    ]
                    msg = user_line[0].replace("User:", "").strip() if user_line else ""
                    return f"Hello! Happy to help with your message ({msg})."
                if "Generate three alternative search queries" in prompt:
                    return "machine learning basics\nml overview\nsupervised learning"
                if "broader, foundational question" in prompt:
                    return "What is artificial intelligence?"
                if "focused sub-questions" in prompt:
                    return "How does machine learning work?"
                if "short hypothetical passage" in prompt:
                    return "Machine learning is a subset of AI trained on data."
                if "Rank the document numbers" in prompt:
                    return "1, 2, 3, 4"
                if "Extract only sentences" in prompt:
                    return "Machine Learning (ML) is a subset of AI trained using examples and data."
                return "Machine Learning is a subset of AI that learns patterns from data [Source 1]."

            rag = AdvancedRAG(
                pdf_path=SAMPLE_PDF,
                db_path=Path(tmp_dir) / "chroma",
                collection_name="test_intent",
                rebuild_index=True,
                embeddings=DeterministicEmbeddings(),
                llm=FakeLLM(_intent_stub_llm),
            )

            # Pure greetings & conversational turns must bypass retrieval and return no sources.
            for msg in ("Hello", "Hi", "Hey", "Good morning", "Good evening", "How are you?", "Thank you", "Bye"):
                self.assertEqual(detect_query_intent(rag.llm, msg), "general_conversation")
                res = rag.ask(msg)
                self.assertEqual(res["sources"], [], f"Unexpected citations for {msg!r}")
                self.assertEqual(res["query_expansions"], {})
                self.assertEqual(res["retrieval_results"], [])
                self.assertFalse(res["stats"].get("retrieval_executed", True))
                self.assertEqual(res["stats"].get("intent"), "general_conversation")
                self.assertIn(msg, res["answer"])

            # Knowledge questions & mixed greeting+question must execute Advanced RAG.
            for query in (
                "What is machine learning?",
                "Explain this document",
                "Hello, explain machine learning",
            ):
                self.assertEqual(detect_query_intent(rag.llm, query), "rag_query")
                res = rag.ask(query)
                self.assertTrue(res["query_expansions"], f"RAG did not run for {query!r}")
                self.assertTrue(res["retrieval_results"], f"No retrieval results for {query!r}")
                self.assertGreater(res["stats"]["generated_queries"], 0)
                self.assertTrue(res["sources"], f"Expected citations for {query!r}")


class RealIndexAndEvaluationTests(unittest.TestCase):
    """Tests executed against the real sample.pdf ChromaDB index and evaluation dataset."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.rag = AdvancedRAG(
            pdf_path=SAMPLE_PDF,
            db_path=CHROMA_DB_DIR,
            collection_name="advanced_rag",
            rebuild_index=False,
            llm=FakeLLM(lambda prompt: "1, 2, 3, 4"),
        )

    def test_normal_retrieval_and_score_tracking(self) -> None:
        results = self.rag.retrieve_baseline("What is Retrieval-Augmented Generation?", top_k=4)
        self.assertEqual(len(results), 4)
        self.assertEqual([r.rank for r in results], [1, 2, 3, 4])
        for r in results:
            self.assertTrue(r.chunk_id)
            self.assertEqual(r.document_id, "sample")
            self.assertEqual(r.metadata.get("filename"), "sample.pdf")
            self.assertIn(r.metadata.get("page_number"), (1, 2))
            self.assertEqual(r.metadata.get("category"), "artificial_intelligence")
            self.assertGreaterEqual(r.normalized_score, 0.0)
            self.assertLessEqual(r.normalized_score, 1.0)
        self.assertEqual(results[0].chunk_id, "286d7219-4b80-4335-a03b-fdd74917b680")

    def test_hybrid_search_and_metadata_filtering(self) -> None:
        # Page 1 filter must only return page 1 chunks.
        page1_docs = self.rag.retrieve_hybrid(
            "What is Machine Learning?",
            top_k=4,
            filters={"document_id": "sample", "page_number": 1},
        )
        self.assertTrue(page1_docs)
        for item in page1_docs:
            self.assertEqual(item.metadata.get("page_number"), 1)
            self.assertEqual(item.document_id, "sample")

        # Page 2 filter for Top-K must find chunk 1b285bd7-... on page 2.
        page2_docs = self.rag.retrieve_hybrid(
            "What does Top-K mean in retrieval?",
            top_k=4,
            filters={"category": "artificial_intelligence", "page_number": 2},
        )
        self.assertTrue(page2_docs)
        self.assertTrue(all(d.metadata.get("page_number") == 2 for d in page2_docs))
        self.assertIn("1b285bd7-a38d-4b37-abe3-10c48cca0773", [d.chunk_id for d in page2_docs])

        # BM25 keyword search respects metadata filters as well.
        bm25_page1 = self.rag.bm25_search("Chroma vector database", k=4, filters={"page_number": 1})
        self.assertTrue(all(d.metadata.get("page_number") == 1 for d in bm25_page1))

    def test_evaluation_dataset_and_metrics_execution(self) -> None:
        cases = load_evaluation_dataset(DATASET_PATH)
        self.assertGreaterEqual(len(cases), 20)
        self.assertTrue(any(c.answerable for c in cases))
        self.assertTrue(any(not c.answerable for c in cases))

        comparison = compare_retrievers(self.rag, cases, k=4, include_llm_stages=False)
        report = format_evaluation_report(comparison)
        self.assertIn("baseline_vector_only", report)
        self.assertIn("improved_hybrid_rrf", report)
        self.assertIn("Precision@K", report)

        hybrid_stats = comparison["strategies"]["improved_hybrid_rrf"]
        self.assertGreaterEqual(hybrid_stats["recall_at_k"], 0.85)
        self.assertGreaterEqual(hybrid_stats["mrr"], 0.85)
        self.assertGreater(hybrid_stats["avg_latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()

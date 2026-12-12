"""Frontend service, ingestion, evaluation-integration, and UI startup tests.

These tests exercise the real backend classes (AdvancedRAG, the evaluation
module) with deterministic fake LLM/embedding objects where possible, and they
run the actual Streamlit entrypoint with Streamlit's AppTest harness. No
retrieval results, scores, or evaluation metrics are mocked at the service or
UI layer.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, List
from unittest import TestCase, mock

from evaluation.dataset import EvaluationCase
from evaluation.evaluate import compare_retrievers, format_evaluation_report
from rag_pipeline import AdvancedRAG
import frontend.services.rag_service as svc

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeLLM:
    """Deterministic stub LLM that avoids network calls in isolated tests."""

    def __init__(self, handler) -> None:
        self._handler = handler

    def invoke(self, prompt: str) -> Any:
        return SimpleNamespace(content=self._handler(prompt))


class DeterministicEmbeddings:
    """Percent-free deterministic character-trigram embeddings for tests."""

    DIM = 64

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.DIM
        lowered = (text or "").lower()
        for idx in range(max(1, len(lowered) - 2)):
            trigram = lowered[idx : idx + 3]
            vec[hash(trigram) % self.DIM] += 1.0
        norm = sum(value * value for value in vec) ** 0.5
        return [value / norm for value in vec] if norm else vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def _stub_llm(prompt: str) -> str:
    """Answer every prompt shape used by the advanced pipeline."""

    if "Generate three alternative search queries" in prompt:
        return "alt query 1\nalt query 2\nalt query 3"
    if "broader, foundational question" in prompt:
        return "What are the foundational concepts?"
    if "focused sub-questions" in prompt:
        return "sub question 1\nsub question 2"
    if "short hypothetical passage" in prompt:
        return "Artificial intelligence and retrieval augmented generation concepts."
    if "Rank the document numbers" in prompt:
        return "1, 2, 3, 4"
    if "Extract only sentences" in prompt:
        return (
            "Artificial Intelligence is a field of computer science focused on "
            "building systems that perform tasks that normally require human "
            "intelligence."
        )
    return "Artificial Intelligence builds systems that perform human-intelligence tasks [Source 1]."


def _make_seed_rag(tmp_dir: str) -> AdvancedRAG:
    documents_dir = Path(tmp_dir) / "documents"
    documents_dir.mkdir(parents=True, exist_ok=True)
    (documents_dir / "seed.txt").write_text(
        "Artificial Intelligence is a field of computer science focused on building "
        "systems that perform tasks normally requiring human intelligence. "
        "Machine learning learns patterns from data. Retrieval augmented generation "
        "retrieves relevant chunks before generating a grounded answer.",
        encoding="utf-8",
    )
    return AdvancedRAG(
        pdf_path=documents_dir,
        db_path=Path(tmp_dir) / "chroma",
        collection_name="frontend_test",
        rebuild_index=True,
        embeddings=DeterministicEmbeddings(),
        llm=FakeLLM(_stub_llm),
    )


class FakeUploadedFile:
    """Minimal stand-in for Streamlit's UploadedFile."""

    def __init__(self, name: str, payload: bytes) -> None:
        self.name = name
        self.size = len(payload)
        self._payload = payload

    def getbuffer(self) -> memoryview:
        return memoryview(self._payload)


class ServiceConfigTests(TestCase):
    """The service layer exposes real configuration without leaking secrets."""

    def test_config_contains_real_paths_and_no_secret_values(self) -> None:
        config = svc.get_config()
        self.assertEqual(config["llm_provider"], "Groq")
        self.assertEqual(config["vector_db"], "ChromaDB")
        self.assertEqual(config["collection_name"], "advanced_rag")
        self.assertTrue(Path(config["documents_dir"]).exists())
        self.assertTrue(Path(config["dataset_path"]).exists())
        self.assertIsInstance(config["api_key_configured"], bool)
        rendered = str(config)
        self.assertNotIn("gsk_", rendered)
        self.assertNotIn("GROQ_API_KEY=", rendered)

    def test_filter_validation_uses_backend_validator(self) -> None:
        validated = svc.validate_filters({"filename": ["sample.pdf"]})
        self.assertEqual(validated, {"filename": {"$in": ["sample.pdf"]}})
        with self.assertRaises(Exception):
            svc.validate_filters({"unsupported_field": "value"})


class IngestionAndInventoryTests(TestCase):
    """Ingestion uses the real backend helpers and updates inventory/BM25."""

    def test_ingest_adds_new_file_and_skips_duplicates(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            rag = _make_seed_rag(tmp_dir)
            before = rag.vectorstore._collection.count()
            self.assertEqual(before, len(rag.corpus_docs))

            new_file = Path(tmp_dir) / "documents" / "extra.txt"
            new_file.write_text(
                "Vector search and BM25 hybrid retrieval improve recall. "
                "Reciprocal rank fusion combines ranked lists.",
                encoding="utf-8",
            )

            result = rag.ingest_files(new_file)
            self.assertEqual(len(result["added"]), 1)
            self.assertGreaterEqual(result["total_chunks_added"], 1)
            after = rag.vectorstore._collection.count()
            self.assertEqual(after, before + result["total_chunks_added"])
            self.assertEqual(after, len(rag.corpus_docs))

            duplicate = rag.ingest_files(new_file)
            self.assertEqual(duplicate["added"], [])
            self.assertEqual(
                duplicate["skipped"][0]["reason"], "already_indexed_filename"
            )
            self.assertEqual(rag.vectorstore._collection.count(), after)

            docs = svc.list_indexed_documents(rag)
            filenames = {doc["filename"] for doc in docs}
            self.assertEqual(filenames, {"seed.txt", "extra.txt"})

    def test_ingest_rejects_unsupported_extension(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            rag = _make_seed_rag(tmp_dir)
            bad_file = Path(tmp_dir) / "notes.md"
            bad_file.write_text("unsupported", encoding="utf-8")
            with self.assertRaises(ValueError):
                rag.ingest_files(bad_file)

    def test_inventory_and_filter_options_come_from_index(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            rag = _make_seed_rag(tmp_dir)
            stats = svc.get_index_stats(rag)
            self.assertEqual(stats["total_documents"], 1)
            self.assertEqual(stats["filenames"], ["seed.txt"])
            self.assertGreater(stats["total_chunks"], 0)

            docs = svc.list_indexed_documents(rag)
            self.assertEqual(docs[0]["filename"], "seed.txt")
            self.assertTrue(docs[0]["chunk_count"] > 0)

            options = svc.get_filter_options(rag)
            self.assertIn("seed.txt", options["filenames"])
            self.assertTrue(options["document_ids"])
            self.assertTrue(svc.document_already_indexed(rag, "seed.txt"))
            self.assertFalse(svc.document_already_indexed(rag, "missing.txt"))

    def test_service_saves_upload_and_indexes_it(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            rag = _make_seed_rag(tmp_dir)
            uploads_dir = Path(tmp_dir) / "uploads"
            uploaded = FakeUploadedFile(
                "uploaded.txt",
                b"Uploaded documents discuss citations, grounding, and evidence.",
            )
            with mock.patch.object(svc, "UPLOADS_DIR", uploads_dir):
                saved = svc.save_uploaded_file(uploaded)
                self.assertTrue(saved.exists())
                self.assertEqual(saved.parent, uploads_dir)
                self.assertEqual(saved.read_text(encoding="utf-8"), uploaded._payload.decode())

                result = svc.ingest_uploaded_files(rag, [uploaded], category="test_category")
            self.assertEqual(len(result["added"]), 1)
            self.assertEqual(result["added"][0]["filename"], "uploaded.txt")
            self.assertEqual(result["failed"], [])

    def test_upload_rejects_unsupported_file_type(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            with mock.patch.object(svc, "UPLOADS_DIR", Path(tmp_dir) / "uploads"):
                with self.assertRaises(ValueError):
                    svc.save_uploaded_file(FakeUploadedFile("bad.md", b"nope"))


class AskPayloadTests(TestCase):
    """ask() exposes the real compressed context and timing the UI displays."""

    def test_ask_returns_compressed_context_and_latency(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            rag = _make_seed_rag(tmp_dir)
            result = rag.ask("What is Artificial Intelligence?", top_k=2)

            for key in (
                "answer",
                "sources",
                "has_sufficient_evidence",
                "retrieval_results",
                "compressed_documents",
                "llm_context_text",
                "stats",
            ):
                self.assertIn(key, result)

            self.assertIn("total_latency_ms", result["stats"])
            self.assertIn("compression_latency_ms", result["stats"])
            self.assertIn("answer_latency_ms", result["stats"])
            self.assertTrue(result["has_sufficient_evidence"])
            self.assertTrue(result["compressed_documents"])
            self.assertTrue(result["llm_context_text"])

            first = result["compressed_documents"][0]
            self.assertIn("context_index", first)
            self.assertIn("chunk_id", first)
            self.assertIn("metadata", first)
            self.assertIn("text", first)
            self.assertIn("[Source 1 |", result["llm_context_text"])

    def test_ask_with_metadata_filter_matching_nothing(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            rag = _make_seed_rag(tmp_dir)
            result = rag.ask(
                "What is Artificial Intelligence?",
                filters={"category": "does_not_exist"},
            )
            self.assertFalse(result["has_sufficient_evidence"])
            self.assertEqual(result["sources"], [])
            self.assertEqual(result["compressed_documents"], [])
            self.assertEqual(result["llm_context_text"], "")
            self.assertIn("total_latency_ms", result["stats"])


class EvaluationIntegrationTests(TestCase):
    """The Evaluation page's service path calls the real evaluation module."""

    def test_compare_retrievers_returns_real_metrics(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            rag = _make_seed_rag(tmp_dir)
            ids = rag.vectorstore.get()["ids"]
            progress_events: List[tuple[str, int, int]] = []
            cases = [
                EvaluationCase(
                    id="case_1",
                    question="What is Artificial Intelligence?",
                    answerable=True,
                    expected_document_ids=ids,
                    expected_sources=["seed.txt"],
                    expected_pages=[1],
                ),
                EvaluationCase(
                    id="case_2",
                    question="How much GPU memory trains a frontier model?",
                    answerable=False,
                ),
            ]
            comparison = compare_retrievers(
                rag,
                cases,
                k=2,
                include_llm_stages=False,
                progress_callback=lambda *event: progress_events.append(event),
            )
            self.assertIn("baseline_vector_only", comparison["strategies"])
            self.assertIn("improved_hybrid_rrf", comparison["strategies"])
            for summary in comparison["strategies"].values():
                self.assertGreaterEqual(summary["precision_at_k"], 0.0)
                self.assertLessEqual(summary["precision_at_k"], 1.0)
                self.assertGreaterEqual(summary["recall_at_k"], 0.0)
                self.assertLessEqual(summary["recall_at_k"], 1.0)
                self.assertGreaterEqual(summary["avg_latency_ms"], 0.0)
            self.assertIn("precision_at_k_delta", comparison["baseline_vs_hybrid_delta"])
            strategies_reported = {name for name, _, _ in progress_events}
            self.assertEqual(
                strategies_reported,
                {"baseline_vector_only", "improved_hybrid_rrf"},
            )
            self.assertEqual(len(progress_events), 2 * len(cases))
            for name in strategies_reported:
                strategy_events = [event for event in progress_events if event[0] == name]
                self.assertEqual(strategy_events[-1][1], len(cases))
                self.assertEqual(strategy_events[-1][2], len(cases))
            report = format_evaluation_report(comparison)
            self.assertIn("baseline_vector_only", report)
            self.assertIn("improved_hybrid_rrf", report)


class StreamlitStartupTests(TestCase):
    """The real Streamlit entrypoint and every page function render cleanly."""

    @staticmethod
    def _assert_renders(at, expected_title: str | None = None) -> None:
        at.run()
        exceptions = [str(exc.value) for exc in at.exception]
        assert not exceptions, f"Streamlit exceptions: {exceptions}"
        if expected_title is not None:
            titles = [title.value for title in at.title]
            assert expected_title in titles, f"Expected title {expected_title}, got {titles}"

    @staticmethod
    def _render_view(module_name: str):
        from streamlit.testing.v1 import AppTest

        source = (
            "import sys\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
            f"from frontend.views import {module_name}\n"
            f"{module_name}.render()\n"
        )
        return AppTest.from_string(source, default_timeout=300)

    def test_entrypoint_starts_on_chat_page(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(PROJECT_ROOT / "frontend" / "streamlit_app.py"), default_timeout=300
        )
        self._assert_renders(at, expected_title="Chat")
        self.assertEqual(len(at.chat_input), 1)
        button_labels = [btn.label for btn in at.button]
        self.assertIn("New conversation", button_labels)
        self.assertIn("Clear conversation", button_labels)

    def test_missing_api_key_is_handled_gracefully(self) -> None:
        import os
        from streamlit.testing.v1 import AppTest

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with mock.patch("frontend.services.rag_service.load_environment"):
                at = AppTest.from_file(
                    str(PROJECT_ROOT / "frontend" / "streamlit_app.py"), default_timeout=300
                )
                self._assert_renders(at, expected_title="Chat")
                self.assertTrue(at.chat_input[0].disabled)
                error_texts = [err.value for err in at.error]
                self.assertTrue(
                    any("GROQ_API_KEY" in txt or "API key missing" in txt for txt in error_texts),
                    f"Expected API key error banner, got {error_texts}",
                )

    def test_documents_page_renders(self) -> None:
        self._assert_renders(self._render_view("documents"), expected_title="Documents")

    def test_analytics_page_renders(self) -> None:
        self._assert_renders(
            self._render_view("analytics"), expected_title="Retrieval Analytics"
        )

    def test_evaluation_page_renders(self) -> None:
        self._assert_renders(self._render_view("evaluation"), expected_title="Evaluation")

    def test_settings_page_renders(self) -> None:
        self._assert_renders(self._render_view("settings"), expected_title="Settings")

    def test_chat_history_with_citations_and_inspector_renders(self) -> None:
        from streamlit.testing.v1 import AppTest

        messages = [
            {"role": "user", "content": "What is Artificial Intelligence?"},
            {
                "role": "assistant",
                "content": "Artificial Intelligence builds systems for intelligent tasks. [Source 1]",
                "sources": [
                    {
                        "source_id": 1,
                        "document_name": "sample.pdf",
                        "source": "C:/docs/sample.pdf",
                        "document_id": "sample",
                        "page_number": 1,
                        "chunk_id": "chunk-1",
                        "excerpt": "Artificial Intelligence is a field of computer science.",
                        "raw_score": 0.42,
                        "normalized_score": 0.81,
                        "score_type": "rrf",
                    }
                ],
                "stats": {
                    "selected_documents": 1,
                    "generated_queries": 3,
                    "unique_fused_documents": 1,
                    "retrieval_latency_ms": 120.0,
                    "reranking_candidates": 1,
                    "compressed_documents": 1,
                    "compressed_rejected": 0,
                    "total_latency_ms": 900.0,
                },
                "retrieval": {
                    "original_query": "What is Artificial Intelligence?",
                    "query_expansions": {"Multi-Query": ["AI definition"]},
                    "retrieval_results": [
                        {
                            "rank": 1,
                            "chunk_id": "chunk-1",
                            "document_id": "sample",
                            "filename": "sample.pdf",
                            "page_number": 1,
                            "category": "artificial_intelligence",
                            "score_type": "rrf",
                            "distance_metric": "l2",
                            "raw_score": 0.42,
                            "normalized_score": 0.81,
                            "metadata": {"filename": "sample.pdf"},
                            "text": "Artificial Intelligence is a field of computer science.",
                        }
                    ],
                    "compressed_documents": [
                        {
                            "context_index": 1,
                            "rank": 1,
                            "chunk_id": "chunk-1",
                            "filename": "sample.pdf",
                            "page_number": 1,
                            "normalized_score": 0.81,
                            "metadata": {"filename": "sample.pdf"},
                            "text": "Artificial Intelligence is a field of computer science.",
                            "supporting_excerpt": "Artificial Intelligence is a field of computer science.",
                        }
                    ],
                    "llm_context_text": "[Source 1 | sample.pdf | page 1 | chunk chunk-1]\\nArtificial Intelligence is a field of computer science.",
                },
                "latency_ms": 900.0,
                "has_sufficient_evidence": True,
            },
        ]
        source = (
            "import sys\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
            "import streamlit as st\n"
            f"st.session_state['messages'] = {messages!r}\n"
            "from frontend.views import chat\n"
            "chat.render()\n"
        )
        at = AppTest.from_string(source, default_timeout=300)
        self._assert_renders(at, expected_title="Chat")
        expander_labels = [expander.label for expander in at.expander]
        self.assertIn(
            "View Retrieval Details",
            expander_labels,
            f"Retrieval inspector expander missing: {expander_labels}",
        )

    def test_analytics_session_charts_render_from_real_log_shape(self) -> None:
        from streamlit.testing.v1 import AppTest

        queries = [
            {
                "question": "What is RAG?",
                "latency_ms": 1234.5,
                "retrieval_latency_ms": 800.0,
                "total_pipeline_latency_ms": 1500.0,
                "retrieved_count": 4,
                "generated_queries": 10,
                "unique_fused_documents": 9,
                "compressed_documents": 3,
                "has_sufficient_evidence": True,
                "top_score": 0.87,
                "all_scores": [0.87, 0.72, 0.51, 0.34],
                "filters": None,
            }
        ]
        source = (
            "import sys\n"
            f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
            "import streamlit as st\n"
            f"st.session_state['analytics'] = {{'queries': {queries!r}}}\n"
            "from frontend.views import analytics\n"
            "analytics.render()\n"
        )
        at = AppTest.from_string(source, default_timeout=300)
        self._assert_renders(at, expected_title="Retrieval Analytics")

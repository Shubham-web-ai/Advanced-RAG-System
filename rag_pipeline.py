"""Orchestrator for the PRO-RAG Advanced Retrieval & Grounded Generation pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from retrieval.citations import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    build_context_block,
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
    build_chunk_metadata,
    derive_document_id,
    generate_deterministic_chunk_uuid,
    normalize_existing_metadata,
    validate_metadata_filters,
)
from retrieval.multi_query import generate_multi_queries
from retrieval.query_rewriting import (
    deduplicate_queries,
    detect_query_intent,
    generate_conversational_response,
)
from retrieval.reranking import rerank_documents
from retrieval.retrieval_scores import (
    ScoreConfig,
    ScoredDocument,
    detect_chroma_distance_metric,
    format_debug_scores,
)
from retrieval.rrf import reciprocal_rank_fusion
from retrieval.step_back import generate_step_back_query


class AdvancedRAG:
    """Modular Advanced RAG pipeline with score tracking, filtering, and citations."""

    SUPPORTED_SOURCE_SUFFIXES = (".pdf", ".txt")

    def __init__(
        self,
        pdf_path: Path,
        db_path: Path,
        collection_name: str = "advanced_rag",
        rebuild_index: bool = False,
        retrieval_k: int = 4,
        candidate_k: int = 12,
        final_k: int = 4,
        default_category: str = "artificial_intelligence",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        score_config: Optional[ScoreConfig] = None,
        embeddings: Optional[Any] = None,
        llm: Optional[Any] = None,
    ) -> None:
        self.pdf_path = Path(pdf_path)
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.retrieval_k = retrieval_k
        self.candidate_k = candidate_k
        self.final_k = final_k
        self.default_category = default_category
        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

        self.embeddings = embeddings or HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.db_path),
        )

        self.llm = llm or ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0,
        )

        self._prepare_index(rebuild_index)
        detected_metric = detect_chroma_distance_metric(self.vectorstore)
        self.score_config = score_config or ScoreConfig(distance_metric=detected_metric)
        self._prepare_bm25()

    # ---------------------------------------------------------
    # 1. DOCUMENT INGESTION & METADATA NORMALIZATION
    # ---------------------------------------------------------

    def _iter_source_files(self) -> List[Path]:
        """Return supported source files (PDF/TXT), recursively for directories."""
        if self.pdf_path.is_dir():
            return sorted(
                path
                for path in self.pdf_path.rglob("*")
                if path.is_file() and path.suffix.lower() in self.SUPPORTED_SOURCE_SUFFIXES
            )
        return [self.pdf_path]

    def _load_single_document_pages(self, source_path: Path) -> List[Document]:
        suffix = source_path.suffix.lower()
        if suffix == ".pdf":
            return PyPDFLoader(str(source_path)).load()
        if suffix == ".txt":
            text = source_path.read_text(encoding="utf-8", errors="replace")
            if not text.strip():
                return []
            return [
                Document(
                    page_content=text,
                    metadata={
                        "source": str(source_path),
                        "filename": source_path.name,
                    },
                )
            ]
        raise ValueError(
            f"Unsupported document type '{suffix}' for {source_path}. "
            f"Supported types: {', '.join(self.SUPPORTED_SOURCE_SUFFIXES)}."
        )

    def _load_document_pages(self) -> List[Document]:
        """Load all supported source files from the configured file or directory."""
        source_files = self._iter_source_files()
        if not source_files:
            raise FileNotFoundError(
                f"No supported documents found at: {self.pdf_path} "
                f"(supported: {', '.join(self.SUPPORTED_SOURCE_SUFFIXES)})"
            )

        pages: List[Document] = []
        for source_file in source_files:
            if not source_file.exists():
                raise FileNotFoundError(f"Document not found: {source_file}")
            pages.extend(self._load_single_document_pages(source_file))
        return pages

    def _load_pdf_pages(self) -> List[Document]:
        """Backwards-compatible alias for the document loader."""
        return self._load_document_pages()

    def _split_pages(
        self,
        pages: Sequence[Document],
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size or self.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.chunk_overlap,
        )
        return splitter.split_documents(pages)

    @staticmethod
    def _content_digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()

    def _prepare_index(self, rebuild_index: bool) -> None:
        reused_chunk_ids: Dict[str, str] = {}
        if rebuild_index:
            # Preserve existing chunk IDs for unchanged chunk content. This keeps
            # evaluation ground-truth IDs valid across rebuilds.
            before = self.vectorstore.get(include=["documents", "metadatas"])
            before_ids = before.get("ids") or []
            before_texts = before.get("documents") or []
            before_metas = before.get("metadatas") or []
            for idx, text in enumerate(before_texts):
                if not text:
                    continue
                meta = before_metas[idx] if idx < len(before_metas) and before_metas[idx] else {}
                chunk_id = str(meta.get("chunk_id") or (before_ids[idx] if idx < len(before_ids) else ""))
                if chunk_id:
                    reused_chunk_ids[self._content_digest(text)] = chunk_id

            print(
                f"Rebuilding ChromaDB collection... "
                f"({len(reused_chunk_ids)} existing chunk IDs available for reuse)"
            )
            self.vectorstore.delete_collection()
            self.vectorstore = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.db_path),
            )

        existing = self.vectorstore.get(include=["metadatas"])
        existing_ids = existing.get("ids") or []
        existing_count = len(existing_ids)

        if existing_count:
            existing_metadatas = existing.get("metadatas") or []
            updated_metadatas, changed = normalize_existing_metadata(
                ids=existing_ids,
                metadatas=existing_metadatas,
                default_source=self.pdf_path,
                default_category=self.default_category,
            )
            if changed:
                self.vectorstore._collection.update(
                    ids=existing_ids,
                    metadatas=updated_metadatas,
                )
            print(f"Existing ChromaDB loaded: {existing_count} chunks")
            return

        print("Indexing documents...")
        pages = self._load_document_pages()
        chunks = self._split_pages(pages)
        if not chunks:
            raise ValueError("No text chunks were extracted from the documents.")

        created_at = datetime.now(timezone.utc).isoformat()
        chunk_ids: List[str] = []
        for idx, chunk in enumerate(chunks):
            source_str = str(chunk.metadata.get("source") or self.pdf_path)
            doc_id = derive_document_id(source_str)
            enriched_meta = build_chunk_metadata(
                chunk.metadata,
                source_path=source_str,
                chunk_index=idx,
                document_id=doc_id,
                category=self.default_category,
                created_at=created_at,
            )
            reused_id = reused_chunk_ids.get(self._content_digest(chunk.page_content))
            chunk_uuid = reused_id or generate_deterministic_chunk_uuid(
                doc_id, enriched_meta["chunk_id"]
            )
            enriched_meta["chunk_id"] = chunk_uuid
            chunk.metadata = enriched_meta
            chunk.id = chunk_uuid
            chunk_ids.append(chunk_uuid)

        self.vectorstore.add_documents(chunks, ids=chunk_ids)
        print(f"Indexed {len(chunks)} chunks successfully.")

    def _expand_ingest_paths(
        self,
        file_paths: Union[str, Path, Sequence[Union[str, Path]]],
    ) -> List[Path]:
        if isinstance(file_paths, (str, Path)):
            raw_paths = [file_paths]
        else:
            raw_paths = list(file_paths)

        expanded: List[Path] = []
        for raw in raw_paths:
            path = Path(raw)
            if path.is_dir():
                expanded.extend(
                    sorted(
                        candidate
                        for candidate in path.rglob("*")
                        if candidate.is_file()
                        and candidate.suffix.lower() in self.SUPPORTED_SOURCE_SUFFIXES
                    )
                )
                continue
            if not path.exists():
                raise FileNotFoundError(f"Document not found: {path}")
            if path.suffix.lower() not in self.SUPPORTED_SOURCE_SUFFIXES:
                raise ValueError(
                    f"Unsupported document type '{path.suffix}' for {path}. "
                    f"Supported types: {', '.join(self.SUPPORTED_SOURCE_SUFFIXES)}."
                )
            expanded.append(path)

        # De-duplicate while preserving order.
        seen = set()
        unique_paths: List[Path] = []
        for path in expanded:
            key = str(path.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            unique_paths.append(path)
        return unique_paths

    def ingest_files(
        self,
        file_paths: Union[str, Path, Sequence[Union[str, Path]]],
        *,
        category: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Incrementally index new PDF/TXT files into the existing collection.

        Duplicate filenames/document_ids are skipped. The local BM25 index is
        refreshed after a successful addition so hybrid retrieval sees the new
        chunks immediately. Retrieval and answering behavior are unchanged.
        """
        category = category or self.default_category
        paths = self._expand_ingest_paths(file_paths)
        if not paths:
            raise ValueError("No supported documents were found to ingest.")

        stored = self.vectorstore.get(include=["metadatas"])
        before_ids = stored.get("ids") or []
        stored_metadatas = stored.get("metadatas") or []

        existing_filenames = set()
        existing_document_ids = set()
        for meta in stored_metadatas:
            meta = meta or {}
            source = str(meta.get("source") or "")
            filename = str(meta.get("filename") or (Path(source).name if source else "")).strip()
            if filename:
                existing_filenames.add(filename.lower())
            document_id = str(meta.get("document_id") or "").strip()
            if document_id:
                existing_document_ids.add(document_id.lower())

        added: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        failed: List[Dict[str, Any]] = []
        created_at = datetime.now(timezone.utc).isoformat()

        for path in paths:
            filename = path.name
            try:
                if filename.lower() in existing_filenames:
                    skipped.append({"filename": filename, "reason": "already_indexed_filename"})
                    continue

                doc_id = derive_document_id(str(path))
                if doc_id.lower() in existing_document_ids:
                    skipped.append({"filename": filename, "reason": "duplicate_document_id"})
                    continue

                pages = self._load_single_document_pages(path)
                if not pages:
                    skipped.append({"filename": filename, "reason": "empty_document"})
                    continue

                chunks = self._split_pages(
                    pages,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                if not chunks:
                    skipped.append({"filename": filename, "reason": "no_text_chunks"})
                    continue

                prepared_ids: List[str] = []
                prepared_chunks: List[Document] = []
                for idx, chunk in enumerate(chunks):
                    source_str = str(chunk.metadata.get("source") or path)
                    enriched_meta = build_chunk_metadata(
                        chunk.metadata,
                        source_path=source_str,
                        chunk_index=idx,
                        document_id=doc_id,
                        category=category,
                        created_at=created_at,
                    )
                    chunk_uuid = generate_deterministic_chunk_uuid(
                        doc_id, enriched_meta["chunk_id"]
                    )
                    enriched_meta["chunk_id"] = chunk_uuid
                    chunk.metadata = enriched_meta
                    chunk.id = chunk_uuid
                    prepared_ids.append(chunk_uuid)
                    prepared_chunks.append(chunk)

                self.vectorstore.add_documents(prepared_chunks, ids=prepared_ids)
                existing_filenames.add(filename.lower())
                existing_document_ids.add(doc_id.lower())
                added.append(
                    {
                        "filename": filename,
                        "source": str(path),
                        "document_id": doc_id,
                        "category": category,
                        "chunks": len(prepared_chunks),
                    }
                )
            except Exception as exc:  # keep per-file failures isolated
                failed.append(
                    {"filename": filename, "error": f"{type(exc).__name__}: {exc}"}
                )

        if added:
            self._prepare_bm25()

        after_count = self.vectorstore._collection.count()
        return {
            "added": added,
            "skipped": skipped,
            "failed": failed,
            "total_chunks_added": sum(item["chunks"] for item in added),
            "before_chunk_count": len(before_ids),
            "after_chunk_count": after_count,
            "category": category,
        }

    def rebuild_index(self) -> Dict[str, Any]:
        """Rebuild the vector store in place from the configured documents path.

        Existing chunk IDs are reused for unchanged chunk content, then the
        in-memory BM25 index is refreshed. The embeddings and LLM clients are
        preserved so the cached frontend instance stays valid.
        """
        self._prepare_index(rebuild_index=True)
        self._prepare_bm25()
        stored = self.vectorstore.get(include=["metadatas"])
        metadatas = stored.get("metadatas") or []
        filenames = {
            str((meta or {}).get("filename") or "")
            for meta in metadatas
            if (meta or {}).get("filename")
        }
        return {
            "chunks": self.vectorstore._collection.count(),
            "documents": len(filenames),
            "filenames": sorted(filenames),
        }

    # ---------------------------------------------------------
    # 2. PREPARE LOCAL BM25 INDEX
    # ---------------------------------------------------------

    def _prepare_bm25(self) -> None:
        stored = self.vectorstore.get(include=["documents", "metadatas"])
        ids = stored.get("ids") or []
        texts = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []

        self.corpus_docs: List[Document] = []
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                continue
            chunk_id = ids[idx] if idx < len(ids) else None
            meta = dict(metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {})
            if chunk_id and not meta.get("chunk_id"):
                meta["chunk_id"] = chunk_id
            self.corpus_docs.append(
                Document(
                    id=chunk_id,
                    page_content=text,
                    metadata=meta,
                )
            )

        if not self.corpus_docs:
            raise ValueError("ChromaDB contains no documents for BM25 indexing.")

        self.bm25_index = BM25Index(self.corpus_docs)
        self.bm25 = self.bm25_index.bm25

    # ---------------------------------------------------------
    # 3. QUERY REWRITING WRAPPERS (PRESERVED API)
    # ---------------------------------------------------------

    def generate_multi_queries(self, question: str) -> List[str]:
        return generate_multi_queries(self.llm, question, limit=3)

    def generate_step_back_query(self, question: str) -> str:
        return generate_step_back_query(self.llm, question)

    def generate_sub_questions(self, question: str) -> List[str]:
        return generate_sub_questions(self.llm, question, limit=4)

    def generate_hypothetical_document(self, question: str) -> str:
        return generate_hypothetical_document(self.llm, question)

    def detect_query_intent(self, question: str) -> str:
        return detect_query_intent(self.llm, question)

    # ---------------------------------------------------------
    # 4. HYBRID RETRIEVAL, FUSION, RERANKING, COMPRESSION
    # ---------------------------------------------------------

    def vector_search(
        self,
        query: str,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[ScoredDocument]:
        return vector_search_with_scores(
            vectorstore=self.vectorstore,
            query=query,
            k=k or self.retrieval_k,
            filters=filters,
            score_config=self.score_config,
        )

    def bm25_search(
        self,
        query: str,
        k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[ScoredDocument]:
        return bm25_search_with_scores(
            bm25_index=self.bm25_index,
            query=query,
            k=k or self.retrieval_k,
            filters=filters,
            score_config=self.score_config,
        )

    def reciprocal_rank_fusion(
        self,
        result_lists: Sequence[Sequence[Any]],
        rrf_k: int = 60,
        top_k: Optional[int] = None,
    ) -> List[ScoredDocument]:
        return reciprocal_rank_fusion(result_lists=result_lists, rrf_k=rrf_k, top_k=top_k)

    def rerank_documents(
        self,
        question: str,
        documents: Sequence[ScoredDocument],
        top_k: Optional[int] = None,
    ) -> List[ScoredDocument]:
        return rerank_documents(self.llm, question, documents, top_k=top_k)

    def compress_document(self, question: str, doc: Any) -> Optional[ScoredDocument]:
        return compress_document(self.llm, question, doc)

    def generate_answer(
        self,
        question: str,
        compressed_docs: Sequence[Any],
    ) -> Tuple[str, List[Dict[str, Any]], bool]:
        return generate_grounded_answer(self.llm, question, compressed_docs)

    # ---------------------------------------------------------
    # 5. RETRIEVAL-ONLY ENTRYPOINTS (BASELINE, HYBRID, ADVANCED)
    # ---------------------------------------------------------

    def retrieve_baseline(
        self,
        question: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[ScoredDocument]:
        """Single-query dense vector retrieval baseline with score tracking."""
        validated = validate_metadata_filters(filters)
        return self.vector_search(
            question,
            k=top_k or self.final_k,
            filters=validated,
        )

    def retrieve_hybrid(
        self,
        question: str,
        top_k: Optional[int] = None,
        per_channel_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[ScoredDocument]:
        """Single-query hybrid (Vector + BM25) + RRF retrieval without LLM calls."""
        validated = validate_metadata_filters(filters)
        k_each = per_channel_k or max(self.retrieval_k, top_k or self.final_k)
        vec_docs, bm25_docs = hybrid_search(
            vectorstore=self.vectorstore,
            bm25_index=self.bm25_index,
            query=question,
            k=k_each,
            filters=validated,
            score_config=self.score_config,
        )
        return self.reciprocal_rank_fusion(
            [vec_docs, bm25_docs],
            top_k=top_k or self.final_k,
        )

    def retrieve(
        self,
        question: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        use_query_expansion: bool = True,
        use_reranking: bool = True,
    ) -> Dict[str, Any]:
        """Run full modular retrieval separately from answer generation."""
        validated_filters = validate_metadata_filters(filters)
        effective_final_k = top_k or self.final_k
        if effective_final_k < 1:
            raise ValueError(f"top_k must be >= 1, got {effective_final_k}.")

        t0 = time.perf_counter()

        if use_query_expansion:
            multi_queries = self.generate_multi_queries(question)
            step_back_query = self.generate_step_back_query(question)
            sub_questions = self.generate_sub_questions(question)
            hypothetical_doc = self.generate_hypothetical_document(question)
            query_expansions: Dict[str, Any] = {
                "Multi-Query": multi_queries,
                "Step-Back": step_back_query,
                "Query Decomposition": sub_questions,
                "HyDE": hypothetical_doc[:500],
            }
            retrieval_queries = [question, *multi_queries, step_back_query, *sub_questions]
            if hypothetical_doc:
                retrieval_queries.append(hypothetical_doc)
            unique_queries = deduplicate_queries(retrieval_queries)
        else:
            query_expansions = {}
            unique_queries = deduplicate_queries([question])

        result_lists: List[List[ScoredDocument]] = []
        for query in unique_queries:
            vec_docs, bm25_docs = hybrid_search(
                vectorstore=self.vectorstore,
                bm25_index=self.bm25_index,
                query=query,
                k=self.retrieval_k,
                filters=validated_filters,
                score_config=self.score_config,
            )
            result_lists.append(vec_docs)
            result_lists.append(bm25_docs)

        fused = self.reciprocal_rank_fusion(result_lists)
        candidate_count = min(self.candidate_k, len(fused))
        candidates = fused[:candidate_count]

        if use_reranking and candidates:
            reranked = self.rerank_documents(question, candidates)
        else:
            reranked = candidates

        selected = reranked[:effective_final_k]
        retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "documents": selected,
            "query_expansions": query_expansions,
            "stats": {
                "generated_queries": len(unique_queries),
                "retrieval_lists": len(result_lists),
                "unique_fused_documents": len(fused),
                "reranking_candidates": candidate_count,
                "selected_documents": len(selected),
                "retrieval_latency_ms": round(retrieval_latency_ms, 2),
                "distance_metric": self.score_config.distance_metric,
                "filters_applied": validated_filters,
            },
        }

    # ---------------------------------------------------------
    # 6. COMPLETE ADVANCED RAG PIPELINE
    # ---------------------------------------------------------

    @staticmethod
    def _serialize_context_documents(
        documents: Sequence[ScoredDocument],
    ) -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []
        for index, item in enumerate(documents, start=1):
            data = item.to_dict(include_text=True)
            data["context_index"] = index
            data["supporting_excerpt"] = item.metadata.get("supporting_excerpt")
            payload.append(data)
        return payload

    def ask(
        self,
        question: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        debug: bool = False,
    ) -> Dict[str, Any]:
        """Execute intent routing, retrieval, compression, grounded answering, and citations."""
        ask_started = time.perf_counter()

        if self.detect_query_intent(question) == "general_conversation":
            answer_started = time.perf_counter()
            answer = generate_conversational_response(self.llm, question)
            answer_ms = round((time.perf_counter() - answer_started) * 1000.0, 2)
            total_ms = round((time.perf_counter() - ask_started) * 1000.0, 2)
            return {
                "answer": answer,
                "sources": [],
                "has_sufficient_evidence": False,
                "query_expansions": {},
                "retrieval_results": [],
                "compressed_documents": [],
                "llm_context_text": "",
                "debug_scores": "Retrieval skipped (general conversation).",
                "stats": {
                    "intent": "general_conversation",
                    "retrieval_executed": False,
                    "generated_queries": 0,
                    "retrieval_lists": 0,
                    "unique_fused_documents": 0,
                    "reranking_candidates": 0,
                    "selected_documents": 0,
                    "compressed_documents": 0,
                    "compressed_rejected": 0,
                    "retrieval_latency_ms": 0.0,
                    "compression_latency_ms": 0.0,
                    "answer_latency_ms": answer_ms,
                    "context_items": 0,
                    "llm_context_chars": 0,
                    "total_latency_ms": total_ms,
                },
            }

        retrieval_output = self.retrieve(
            question,
            top_k=top_k,
            filters=filters,
            use_query_expansion=True,
            use_reranking=True,
        )
        selected: List[ScoredDocument] = retrieval_output["documents"]
        query_expansions = retrieval_output["query_expansions"]
        stats = dict(retrieval_output["stats"])

        if not selected:
            stats["compressed_documents"] = 0
            stats["compressed_rejected"] = 0
            stats["compression_latency_ms"] = 0.0
            stats["answer_latency_ms"] = 0.0
            stats["context_items"] = 0
            stats["llm_context_chars"] = 0
            stats["total_latency_ms"] = round((time.perf_counter() - ask_started) * 1000.0, 2)
            return {
                "answer": f"{INSUFFICIENT_EVIDENCE_MESSAGE} No matching chunks were retrieved.",
                "sources": [],
                "has_sufficient_evidence": False,
                "query_expansions": query_expansions,
                "retrieval_results": [],
                "compressed_documents": [],
                "llm_context_text": "",
                "debug_scores": "No documents retrieved.",
                "stats": stats,
            }

        compression_started = time.perf_counter()
        compressed_docs, rejected_count = compress_documents(self.llm, question, selected)
        stats["compression_latency_ms"] = round(
            (time.perf_counter() - compression_started) * 1000.0, 2
        )
        stats["compressed_documents"] = len(compressed_docs)
        stats["compressed_rejected"] = rejected_count

        if not compressed_docs:
            # All retrieved chunks were judged irrelevant by contextual compression.
            stats["answer_latency_ms"] = 0.0
            stats["context_items"] = 0
            stats["llm_context_chars"] = 0
            stats["total_latency_ms"] = round((time.perf_counter() - ask_started) * 1000.0, 2)
            return {
                "answer": (
                    f"{INSUFFICIENT_EVIDENCE_MESSAGE} "
                    "Retrieved chunks did not contain supporting evidence."
                ),
                "sources": [],
                "has_sufficient_evidence": False,
                "query_expansions": query_expansions,
                "retrieval_results": [item.to_dict(include_text=True) for item in selected],
                "compressed_documents": [],
                "llm_context_text": "",
                "debug_scores": format_debug_scores(selected),
                "stats": stats,
            }

        answer_started = time.perf_counter()
        answer, sources, has_evidence = self.generate_answer(question, compressed_docs)
        stats["answer_latency_ms"] = round((time.perf_counter() - answer_started) * 1000.0, 2)

        llm_context_text = build_context_block(compressed_docs)
        compressed_payload = self._serialize_context_documents(compressed_docs)
        stats["context_items"] = len(compressed_payload)
        stats["llm_context_chars"] = len(llm_context_text)
        stats["total_latency_ms"] = round((time.perf_counter() - ask_started) * 1000.0, 2)

        debug_scores = format_debug_scores(selected)
        if debug:
            print("\n--- Retrieval Scores (Debug) ---")
            print(debug_scores)
            print("\n--- Verified Citations ---")
            print(format_citations(sources))

        return {
            "answer": answer,
            "sources": sources,
            "has_sufficient_evidence": has_evidence,
            "query_expansions": query_expansions,
            "retrieval_results": [item.to_dict(include_text=True) for item in selected],
            "compressed_documents": compressed_payload,
            "llm_context_text": llm_context_text,
            "debug_scores": debug_scores,
            "stats": stats,
        }

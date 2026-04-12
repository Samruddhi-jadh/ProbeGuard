"""
Chunk Fracture Probe — ProbeGuard Phase 1

Detects failures caused by answers spanning chunk boundaries.

Mechanism:
  1. Index corpus with chunking (simulates production)
  2. Index same corpus WITHOUT chunking (full documents)
  3. For each query, compare top-k results from both indices
  4. When chunked retrieval misses documents that full-doc retrieval finds
     → chunk boundary fracture detected
  5. FractureScore = 1 - (overlap / full_doc_top_k)
"""

import logging
import uuid
from dataclasses import dataclass, field
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from probeguard.config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class ChunkFractureResult:
    query: str
    chunked_doc_ids: list[str]
    fulldoc_doc_ids: list[str]
    missed_doc_ids: list[str]          # In full-doc results but not chunked
    fracture_score: float              # 0.0 = no fracture, 1.0 = complete fracture
    is_fractured: bool
    fracture_evidence: str
    chunk_size_used: int
    chunk_overlap_used: int


@dataclass
class ChunkFractureReport:
    total_queries: int
    fractured_queries: int
    fracture_rate: float
    mean_fracture_score: float
    results: list[ChunkFractureResult]
    config_used: dict


def _chunk_document(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Word-level chunking with overlap.
    Industry standard: split on words, not characters, to preserve semantic units.
    """
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += chunk_size - overlap

    return chunks


def _normalize_doc_id(doc_id: str) -> str:
    """
    Strip chunk suffix to get parent document ID.
    e.g., 'doc_001__chunk_3' → 'doc_001'
    """
    return doc_id.split("__chunk_")[0]


class ChunkFractureProbe:
    """
    Probes a RAG pipeline for chunk boundary fracture failures.

    Usage:
        probe = ChunkFractureProbe()
        probe.build_indices(documents, doc_ids)
        report = probe.run(queries)
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        top_k: int = None,
        fracture_threshold: float = None,
        persist_dir: str = ".chroma_probe",
    ):
        self.chunk_size = chunk_size or CONFIG.chunk_size
        self.chunk_overlap = chunk_overlap or CONFIG.chunk_overlap
        self.top_k = top_k or CONFIG.default_top_k
        self.fracture_threshold = fracture_threshold or CONFIG.chunk_fracture_overlap_threshold
        self.persist_dir = persist_dir

        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=CONFIG.embedding_model
        )

        self.chroma_client = chromadb.PersistentClient(path=persist_dir)

        # Two separate collections: chunked and full-document
        self._chunked_collection_name = "probe_chunked"
        self._fulldoc_collection_name = "probe_fulldoc"

        self.chunked_collection = None
        self.fulldoc_collection = None

        logger.info(
            f"ChunkFractureProbe initialized: chunk_size={self.chunk_size}, "
            f"overlap={self.chunk_overlap}, top_k={self.top_k}"
        )

    def build_indices(
        self,
        documents: list[str],
        doc_ids: list[str],
        metadatas: list[dict] | None = None,
        force_rebuild: bool = False,
    ) -> dict:
        """
        Build both chunked and full-document indices.

        Returns stats dict with chunk counts.
        """
        if force_rebuild:
            for name in [self._chunked_collection_name, self._fulldoc_collection_name]:
                try:
                    self.chroma_client.delete_collection(name)
                except Exception:
                    pass

        self.fulldoc_collection = self.chroma_client.get_or_create_collection(
            name=self._fulldoc_collection_name,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )

        self.chunked_collection = self.chroma_client.get_or_create_collection(
            name=self._chunked_collection_name,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )

        # Ingest full documents
        if metadatas is None:
            metadatas = [{"source": doc_id, "type": "full"} for doc_id in doc_ids]

        self.fulldoc_collection.upsert(
            documents=documents,
            ids=doc_ids,
            metadatas=metadatas,
        )

        # Ingest chunked documents
        all_chunks = []
        all_chunk_ids = []
        all_chunk_meta = []
        total_chunks = 0

        for doc, doc_id, meta in zip(documents, doc_ids, metadatas):
            chunks = _chunk_document(doc, self.chunk_size, self.chunk_overlap)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}__chunk_{i}"
                all_chunks.append(chunk)
                all_chunk_ids.append(chunk_id)
                all_chunk_meta.append({
                    **meta,
                    "parent_doc_id": doc_id,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "type": "chunk",
                })
            total_chunks += len(chunks)

        self.chunked_collection.upsert(
            documents=all_chunks,
            ids=all_chunk_ids,
            metadatas=all_chunk_meta,
        )

        stats = {
            "total_documents": len(documents),
            "total_chunks": total_chunks,
            "avg_chunks_per_doc": round(total_chunks / len(documents), 2),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }
        logger.info(f"Indices built: {stats}")
        return stats

    def probe_query(self, query: str) -> ChunkFractureResult:
        """
        Run fracture detection on a single query.
        Core detection logic: compare chunked vs full-doc retrieval.
        """
        if self.chunked_collection is None or self.fulldoc_collection is None:
            raise RuntimeError("Call build_indices() before probe_query()")

        n_chunked = min(self.top_k * 3, self.chunked_collection.count())
        n_fulldoc = min(self.top_k, self.fulldoc_collection.count())

        chunked_results = self.chunked_collection.query(
            query_texts=[query],
            n_results=n_chunked,
            include=["documents", "distances", "metadatas"],
        )

        fulldoc_results = self.fulldoc_collection.query(
            query_texts=[query],
            n_results=n_fulldoc,
            include=["documents", "distances", "metadatas"],
        )

        # Normalize chunk IDs to parent doc IDs
        chunked_parent_ids = list(dict.fromkeys([
            _normalize_doc_id(cid)
            for cid in chunked_results["ids"][0]
        ]))[:self.top_k]

        fulldoc_ids = fulldoc_results["ids"][0]

        # Missed = in full-doc top-k but not recovered by chunked retrieval
        missed = [
            doc_id for doc_id in fulldoc_ids
            if doc_id not in chunked_parent_ids
        ]

        overlap = len(fulldoc_ids) - len(missed)
        fracture_score = 1.0 - (overlap / len(fulldoc_ids)) if fulldoc_ids else 0.0
        is_fractured = fracture_score > (1.0 - self.fracture_threshold)

        evidence = (
            f"Full-doc retrieval found {len(fulldoc_ids)} docs; "
            f"chunked retrieval recovered {overlap} of them. "
            f"Missed parent docs: {missed}"
        ) if is_fractured else (
            f"No fracture detected. All {len(fulldoc_ids)} full-doc results "
            f"recovered by chunked retrieval."
        )

        return ChunkFractureResult(
            query=query,
            chunked_doc_ids=chunked_parent_ids,
            fulldoc_doc_ids=fulldoc_ids,
            missed_doc_ids=missed,
            fracture_score=round(fracture_score, 4),
            is_fractured=is_fractured,
            fracture_evidence=evidence,
            chunk_size_used=self.chunk_size,
            chunk_overlap_used=self.chunk_overlap,
        )

    def run(self, queries: list[str]) -> ChunkFractureReport:
        """
        Run fracture probe on a list of queries.
        Returns full structured report.
        """
        results = []
        for query in queries:
            result = self.probe_query(query)
            results.append(result)
            logger.debug(
                f"Query: '{query[:60]}...' | "
                f"Fractured: {result.is_fractured} | "
                f"Score: {result.fracture_score}"
            )

        fractured = [r for r in results if r.is_fractured]
        fracture_rate = len(fractured) / len(results) if results else 0.0
        mean_score = sum(r.fracture_score for r in results) / len(results) if results else 0.0

        report = ChunkFractureReport(
            total_queries=len(queries),
            fractured_queries=len(fractured),
            fracture_rate=round(fracture_rate, 4),
            mean_fracture_score=round(mean_score, 4),
            results=results,
            config_used={
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "top_k": self.top_k,
                "fracture_threshold": self.fracture_threshold,
                "embedding_model": CONFIG.embedding_model,
            },
        )

        logger.info(
            f"ChunkFracture run complete: {len(fractured)}/{len(queries)} queries fractured "
            f"({fracture_rate*100:.1f}%) | Mean score: {mean_score:.4f}"
        )
        return report
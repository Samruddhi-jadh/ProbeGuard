"""
ProbeGenerator — orchestrates all Phase 1 probes.
Single entry point for running the full probe battery.
"""

import logging
from dataclasses import dataclass

import chromadb
from chromadb.utils import embedding_functions

from probeguard.config import CONFIG
from probeguard.probes.chunk_fracture import ChunkFractureProbe, ChunkFractureReport
from probeguard.probes.retrieval_gap import RetrievalGapProbe, RetrievalGapReport

logger = logging.getLogger(__name__)


@dataclass
class Phase1Report:
    chunk_fracture: ChunkFractureReport
    retrieval_gap: RetrievalGapReport
    summary: dict


class ProbeGenerator:
    """
    Orchestrates all ProbeGuard probes.
    Phase 1: ChunkFracture + RetrievalGap
    """

    def __init__(self, persist_dir: str = ".chroma_probe"):
        self.persist_dir = persist_dir
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=CONFIG.embedding_model
        )
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        self.retrieval_collection = self.chroma_client.get_or_create_collection(
            name="probe_retrieval_gap",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )
        self.fulldoc_collection = self.chroma_client.get_or_create_collection(
            name="probe_fulldoc",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )
    def ingest_fulldocs(
        self,
        documents: list[str],
        doc_ids: list[str],
    ) -> None:
        logger.info("Ingesting full documents for RAGSurgeon...")
        self.fulldoc_collection.upsert(
            documents=documents,
            ids=doc_ids
        )

    def ingest_for_retrieval_gap(
        self,
        documents: list[str],
        doc_ids: list[str],
    ) -> None:
        self.retrieval_collection.upsert(documents=documents, ids=doc_ids)

    def run_phase1(
        self,
        documents: list[str],
        doc_ids: list[str],
        queries: list[str],
        force_rebuild: bool = False,
    ) -> Phase1Report:
        """
        Run full Phase 1 probe battery.
        """
        logger.info("=== ProbeGuard Phase 1 Starting ===")

        # Ingest full docs (for RAGSurgeon later)
        self.ingest_fulldocs(documents, doc_ids)

        # Chunk Fracture
        logger.info("Running ChunkFractureProbe...")
        cf_probe = ChunkFractureProbe(persist_dir=self.persist_dir + "_cf")
        cf_probe.build_indices(documents, doc_ids, force_rebuild=force_rebuild)
        cf_report = cf_probe.run(queries)

        # Retrieval Gap
        logger.info("Running RetrievalGapProbe...")
        self.ingest_for_retrieval_gap(documents, doc_ids)
        rg_probe = RetrievalGapProbe(
        collection=self.retrieval_collection
            )
        rg_report = rg_probe.run(queries)

        summary = {
            "total_queries": len(queries),
            "chunk_fracture_rate": cf_report.fracture_rate,
            "retrieval_gap_rate": rg_report.gap_rate,
            "combined_failure_rate": round(
                1 - (1 - cf_report.fracture_rate) * (1 - rg_report.gap_rate), 4
            ),
            "phase": 1,
            "probes_run": ["chunk_fracture", "retrieval_gap"],
        }

        logger.info(f"=== Phase 1 Complete: {summary} ===")
        return Phase1Report(
            chunk_fracture=cf_report,
            retrieval_gap=rg_report,
            summary=summary,
        )
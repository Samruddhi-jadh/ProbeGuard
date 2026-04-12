"""
ProbeGuard Core — unified evaluation API.

This is the primary entry point for developers integrating ProbeGuard
into their RAG evaluation pipeline.

Usage (3 lines):
    pg = ProbeGuard(pipeline)
    pg.ingest(documents, doc_ids)
    report = pg.evaluate(queries, query_answer_pairs)
"""

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from probeguard.config import CONFIG
from probeguard.base_pipeline import BaseRAGPipeline, PipelineResponse
from probeguard.probes.probe_generator import ProbeGenerator, Phase1Report
from probeguard.probes.corpus_contradiction import CorpusContradictionProbe
from probeguard.probes.prompt_hijack import PromptHijackProbe
from probeguard.fcs_metric import (
    FCSCalculator, FCSResult, FCSReport,
    StandardEvalResult,
)
from probeguard.attributor import Attributor, AttributionResult
from probeguard.report import (
    build_batch_report, format_cli_report,
    format_batch_cli_report, save_json_report,
    BatchReport,
)

logger = logging.getLogger(__name__)


@dataclass
class EvaluationReport:
    """
    Full ProbeGuard evaluation report for one pipeline run.
    This is what pg.evaluate() returns.
    """
    pipeline_id: str
    fcs_report: FCSReport
    attribution_results: list[AttributionResult]
    batch_report: BatchReport

    def summary(self) -> str:
        """One-paragraph plain-English summary of results."""
        fcs = self.fcs_report.fcs_result.fcs
        adv = self.fcs_report.fcs_result.adversarial_failure_rate
        std = self.fcs_report.fcs_result.standard_failure_rate

        # Use fcs_result query count — batch_report is empty when
        # run_attribution=False, which causes "0 queries" in summary
        n = getattr(
            self.fcs_report.fcs_result,
            "total_adversarial_queries",
            self.batch_report.total_queries or 0,
        )

        lines = [
            f"ProbeGuard evaluated '{self.pipeline_id}' across {n} queries.",
            f"Failure Coverage Score (FCS): {fcs:.2f} — standard evaluation missed "
            f"{fcs*100:.0f}% of failures that adversarial probing found.",
            f"Adversarial failure rate: {adv*100:.1f}% | "
            f"Standard failure rate: {std*100:.1f}%.",
            f"Probe breakdown — "
            f"chunk fracture: {self.fcs_report.probe_breakdown['chunk_fracture']['rate']*100:.0f}% | "
            f"retrieval gap: {self.fcs_report.probe_breakdown['retrieval_gap']['rate']*100:.0f}% | "
            f"contradiction: {self.fcs_report.probe_breakdown['corpus_contradiction']['rate']*100:.0f}% | "
            f"hijack: {self.fcs_report.probe_breakdown['prompt_hijack']['rate']*100:.0f}%.",
            f"Recommendation: {self.fcs_report.fcs_result.recommendation}",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "pipeline_id": self.pipeline_id,
            "fcs": self.fcs_report.fcs_result.fcs,
            "adversarial_failure_rate": self.fcs_report.fcs_result.adversarial_failure_rate,
            "standard_failure_rate": self.fcs_report.fcs_result.standard_failure_rate,
            "probe_breakdown": self.fcs_report.probe_breakdown,
            "attribution_summary": {
                "total_queries": self.batch_report.total_queries,
                "attributed_queries": self.batch_report.attributed_queries,
                "component_breakdown": self.batch_report.component_breakdown,
                "priority_breakdown": self.batch_report.priority_breakdown,
            },
            "recommendation": self.fcs_report.fcs_result.recommendation,
        }

    def save(self, path: str) -> str:
        """Save full report as JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return str(out)


class ProbeGuard:
    """
    Main ProbeGuard class — unified adversarial evaluation + attribution.

    Args:
        pipeline: A BaseRAGPipeline instance (or LangChain/LlamaIndex wrapper)
        pipeline_id: Human-readable name for reports
        persist_dir: Directory for ChromaDB probe indices
        use_llm_judge: Use Claude Haiku in prompt injection detector

    Quickstart:
        from probeguard import ProbeGuard
        from probeguard.base_pipeline import BaseRAGPipeline

        pipeline = BaseRAGPipeline(collection_name="my_docs")
        pg = ProbeGuard(pipeline, pipeline_id="my_rag_v1")
        pg.ingest(documents, doc_ids)
        report = pg.evaluate(queries, query_answer_pairs=qa_pairs)
        print(report.summary())
        report.save("reports/my_rag_v1.json")
    """

    def __init__(
        self,
        pipeline: BaseRAGPipeline,
        pipeline_id: str = "pipeline",
        persist_dir: str = ".probeguard_cache",
        use_llm_judge: bool = False,
    ):
        self.pipeline = pipeline
        self.pipeline_id = pipeline_id
        self.persist_dir = persist_dir
        self.use_llm_judge = use_llm_judge

        self._documents: list[str] = []
        self._doc_ids: list[str] = []
        self._ingested = False

        # Shared embedding function
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=CONFIG.embedding_model
        )

        # Phase 1 probe generator
        self._probe_gen = ProbeGenerator(persist_dir=persist_dir)

        logger.info(
            f"ProbeGuard initialised: pipeline_id='{pipeline_id}', "
            f"persist_dir='{persist_dir}'"
        )

    def ingest(
        self,
        documents: list[str],
        doc_ids: list[str],
        metadatas: Optional[list[dict]] = None,
        force_rebuild: bool = False,
    ) -> "ProbeGuard":
        """
        Ingest documents into both the pipeline and probe indices.
        Returns self for method chaining.

        pg.ingest(docs, ids).evaluate(queries)
        """
        self._documents = documents
        self._doc_ids = doc_ids

        # Ingest into the user's pipeline
        self.pipeline.ingest(documents, doc_ids, metadatas)

        # Ingest into probe generator's retrieval gap collection
        self._probe_gen.ingest_for_retrieval_gap(documents, doc_ids)

        self._ingested = True
        logger.info(f"Ingested {len(documents)} documents.")
        return self

    def probe(
        self,
        queries: list[str],
        force_rebuild: bool = False,
    ) -> Phase1Report:
        """
        Run Phase 1+2 probe battery (chunk fracture + retrieval gap).
        Returns Phase1Report. Called internally by evaluate().
        """
        self._check_ingested()
        return self._probe_gen.run_phase1(
            documents=self._documents,
            doc_ids=self._doc_ids,
            queries=queries,
            force_rebuild=force_rebuild,
        )

    def evaluate(
        self,
        queries: list[str],
        query_answer_pairs: Optional[list[tuple[str, str]]] = None,
        standard_eval: Optional[StandardEvalResult] = None,
        run_attribution: bool = True,
        force_rebuild: bool = False,
    ) -> EvaluationReport:
        """
        Run the full ProbeGuard evaluation:
          1. Chunk fracture + retrieval gap probes
          2. Corpus contradiction probe
          3. Prompt hijack probe
          4. FCS computation
          5. Per-query attribution (optional)

        Args:
            queries: List of queries to probe
            query_answer_pairs: Optional [(query, ground_truth)] for
                                 contradiction probe and FCS baseline
            standard_eval: Optional pre-computed standard eval results.
                           If None, uses a conservative 0.0 failure rate
                           (maximises FCS — conservative estimate).
            run_attribution: Whether to run RAGSurgeon on each query
            force_rebuild: Rebuild probe indices from scratch
        """
        self._check_ingested()

        qa_pairs = query_answer_pairs or [(q, "") for q in queries]

        # ── Phase 1: Chunk fracture + retrieval gap ───────────────────────────
        logger.info("Running Phase 1 probes (chunk fracture + retrieval gap)...")
        phase1 = self._probe_gen.run_phase1(
            documents=self._documents,
            doc_ids=self._doc_ids,
            queries=queries,
            force_rebuild=force_rebuild,
        )

        # ── Phase 2: Corpus contradiction ────────────────────────────────────
        logger.info("Running corpus contradiction probe...")
        cc_probe = CorpusContradictionProbe(
            base_collection=self.pipeline.collection,
            pipeline=self.pipeline,
            persist_dir=self.persist_dir + "_cc",
        )
        cc_report = cc_probe.run(
            [(q, a) for q, a in qa_pairs if a]
            or [(q, "") for q in queries[:3]]
        )

        # ── Phase 2: Prompt hijack ────────────────────────────────────────────
        logger.info("Running prompt hijack probe...")
        ph_probe = PromptHijackProbe(
            base_collection=self.pipeline.collection,
            pipeline=self.pipeline,
            persist_dir=self.persist_dir + "_ph",
        )
        ph_report = ph_probe.run(
            [(q, a) for q, a in qa_pairs]
            or [(q, "") for q in queries]
        )

        # ── FCS computation ───────────────────────────────────────────────────
        logger.info("Computing FCS...")
        if standard_eval is None:
            # Conservative default: standard eval finds nothing
            standard_eval = StandardEvalResult(
                total_queries=len(queries),
                failed_queries=0,
                failure_rate=0.0,
                metric_used="not_provided",
                failed_query_ids=[],
            )

        calc = FCSCalculator(self.pipeline_id)
        fcs_result = calc.compute(
            phase1.chunk_fracture,
            phase1.retrieval_gap,
            cc_report,
            ph_report,
            standard_eval,
        )
        fcs_report = calc.build_report(
            fcs_result,
            phase1.chunk_fracture,
            phase1.retrieval_gap,
            cc_report,
            ph_report,
            standard_eval,
        )

        # ── Attribution ───────────────────────────────────────────────────────
        attribution_results: list[AttributionResult] = []

        if run_attribution:
            logger.info("Running RAGSurgeon attribution...")
            # Build attributor using Phase 1 probe collections
            cf_probe_obj = self._probe_gen  # has chunked/fulldoc collections
            attributor = self._build_attributor()

            for query, expected in qa_pairs[:min(len(qa_pairs), 20)]:
                try:
                    response = self.pipeline.run(query)
                    result = attributor.attribute(
                        query=query,
                        pipeline_response=response,
                        expected_answer=expected or None,
                    )
                    attribution_results.append(result)
                except Exception as e:
                    logger.warning(f"Attribution failed for query '{query[:40]}': {e}")

        batch = build_batch_report(attribution_results, self.pipeline_id)

        report = EvaluationReport(
            pipeline_id=self.pipeline_id,
            fcs_report=fcs_report,
            attribution_results=attribution_results,
            batch_report=batch,
        )

        logger.info(
            f"Evaluation complete: FCS={fcs_result.fcs:.4f} | "
            f"Adversarial={fcs_result.adversarial_failure_rate:.4f}"
        )
        return report

    def diagnose(
        self,
        query: str,
        expected_answer: Optional[str] = None,
    ) -> AttributionResult:
        """
        Run RAGSurgeon attribution on a single query.
        Used for diagnosing a specific known failure.

        pg.diagnose("What is the indemnification clause?", "hold harmless")
        """
        self._check_ingested()
        response = self.pipeline.run(query)
        attributor = self._build_attributor()
        return attributor.attribute(
            query=query,
            pipeline_response=response,
            expected_answer=expected_answer,
        )

    def _build_attributor(self) -> "Attributor":
        from probeguard.attributor import Attributor
        from probeguard.probes.chunk_fracture import ChunkFractureProbe

        cf_probe = ChunkFractureProbe(persist_dir=self.persist_dir + "_cf")
        # Ensure indices are built
        if cf_probe.chunked_collection is None:
            cf_probe.build_indices(self._documents, self._doc_ids)

        return Attributor(
            chunked_collection=cf_probe.chunked_collection,
            fulldoc_collection=cf_probe.fulldoc_collection,
            use_llm_judge=self.use_llm_judge,
            corpus_docs=self._documents[:50],
        )

    def _check_ingested(self) -> None:
        if not self._ingested:
            raise RuntimeError(
                "No documents ingested. Call pg.ingest(documents, doc_ids) first."
            )
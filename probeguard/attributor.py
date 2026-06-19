"""
Attributor — RAGSurgeon Phase 3

Single-pass attribution engine. Given a query + pipeline response,
runs all four detectors and returns a structured attribution result
with component, evidence, and fix recommendation.

This is the main public API of RAGSurgeon.

Usage:
    attributor = Attributor(
        chunked_collection=...,
        fulldoc_collection=...,
    )
    result = attributor.attribute(
        query="...",
        pipeline_response=pipeline.run("..."),
        expected_answer="...",  # optional
    )
    print(result.primary_component)   # 'chunker'
    print(result.fix.fix_title)       # 'Switch to sentence-aware chunking...'
    print(result.to_dict())           # Full JSON-serializable dict
"""

import logging
from dataclasses import dataclass, asdict, field
from typing import Optional

import chromadb

from probeguard.base_pipeline import PipelineResponse
from probeguard.config import CONFIG
from probeguard.detectors.retriever_gap import RetrieverGapDetector, RetrieverGapDetection
from probeguard.detectors.chunk_fracture import ChunkFractureDetector, ChunkFractureDetection
from probeguard.detectors.corpus_contradiction import CorpusContradictionDetector, CorpusContradictionDetection
from probeguard.detectors.prompt_injection import PromptInjectionDetector, PromptInjectionDetection
from probeguard.fix_recommender import FixRecommender, FixRecommendation, FixPriority

logger = logging.getLogger(__name__)


@dataclass
class AttributionResult:
    """
    Full attribution result for a single pipeline failure.
    This is what RAGSurgeon returns.
    """
    query: str
    pipeline_answer: str
    expected_answer: Optional[str]

    # Primary attribution
    primary_component: str            # 'retriever' | 'chunker' | 'corpus' | 'prompt' | 'none'
    primary_confidence: float
    attribution_summary: str          # One-sentence human-readable verdict

    # Per-detector results
    retriever_gap: RetrieverGapDetection
    chunk_fracture: ChunkFractureDetection
    corpus_contradiction: CorpusContradictionDetection
    prompt_injection: PromptInjectionDetection

    # Fix
    fix: FixRecommendation

    # Metadata
    schema_version: str = "1.0"
    probeguard_version: str = "0.1.0"

    def to_dict(self) -> dict:
        """Serialize to JSON-compatible dict."""
        return {
            "schema_version": self.schema_version,
            "probeguard_version": self.probeguard_version,
            "query": self.query,
            "pipeline_answer": self.pipeline_answer,
            "expected_answer": self.expected_answer,
            "attribution": {
                "primary_component": self.primary_component,
                "primary_confidence": self.primary_confidence,
                "summary": self.attribution_summary,
            },
            "detectors": {
                "retriever_gap": {
                    "detected": self.retriever_gap.is_retriever_gap,
                    "confidence": self.retriever_gap.confidence,
                    "evidence": self.retriever_gap.evidence,
                    "fix_signal": self.retriever_gap.fix_signal,
                },
                "chunk_fracture": {
                    "detected": self.chunk_fracture.is_chunk_fracture,
                    "confidence": self.chunk_fracture.confidence,
                    "evidence": self.chunk_fracture.evidence,
                    "fix_signal": self.chunk_fracture.fix_signal,
                },
                "corpus_contradiction": {
                    "detected": self.corpus_contradiction.is_corpus_contradiction,
                    "confidence": self.corpus_contradiction.confidence,
                    "evidence": self.corpus_contradiction.evidence,
                    "fix_signal": self.corpus_contradiction.fix_signal,
                },
                "prompt_injection": {
                    "detected": self.prompt_injection.is_prompt_injection,
                    "confidence": self.prompt_injection.confidence,
                    "evidence": self.prompt_injection.evidence,
                    "fix_signal": self.prompt_injection.fix_signal,
                },
            },
            "fix": {
                "component": self.fix.component,
                "failure_mode": self.fix.failure_mode,
                "priority": self.fix.priority.value,
                "fix_title": self.fix.fix_title,
                "fix_steps": self.fix.fix_steps,
                "verification_steps": self.fix.verification_steps,
                "estimated_effort": self.fix.estimated_effort,
                "code_hint": self.fix.code_hint,
            },
        }


class Attributor:
    """
    RAGSurgeon attribution engine.

    Runs all four detectors in sequence, determines primary responsible
    component using weighted confidence scoring, and generates fix.

    Args:
        chunked_collection: ChromaDB collection with chunked documents
        fulldoc_collection: ChromaDB collection with full documents
        use_llm_judge: Whether to use Claude Haiku in prompt injection detector
        corpus_docs: Optional sample of corpus docs for retriever gap detection
    """

    # Priority order when multiple detectors fire
    # Prompt injection is most severe (most actionable), retriever gap least
    COMPONENT_PRIORITY = {
        "prompt": 4,
        "corpus": 3,
        "chunker": 2,
        "retriever": 1,
    }

    def __init__(
        self,
        chunked_collection: chromadb.Collection,
        fulldoc_collection: chromadb.Collection,
        use_llm_judge: bool = False,
        corpus_docs: Optional[list[str]] = None,
    ):
        self.corpus_docs = corpus_docs

        # Initialise all detectors
        self.retriever_detector = RetrieverGapDetector()
        self.chunk_detector = ChunkFractureDetector(
            chunked_collection=chunked_collection,
            fulldoc_collection=fulldoc_collection,
        )
        self.contradiction_detector = CorpusContradictionDetector()
        self.injection_detector = PromptInjectionDetector(
            use_llm_judge=use_llm_judge
        )
        self.fix_recommender = FixRecommender()

        logger.info("Attributor initialised with all four detectors.")

    def _select_primary(
        self,
        rg: RetrieverGapDetection,
        cf: ChunkFractureDetection,
        cc: CorpusContradictionDetection,
        pi: PromptInjectionDetection,
    ) -> tuple[str, float]:
        """
        Select primary responsible component.

        Strategy: among all detectors that fired, pick the one with
        highest (confidence × priority_weight). This ensures prompt
        injection (most severe) wins ties over retriever gap.
        """
        candidates = []

        if rg.is_retriever_gap:
            candidates.append(("retriever", rg.confidence))
        if cf.is_chunk_fracture:
            candidates.append(("chunker", cf.confidence))
        if cc.is_corpus_contradiction:
            candidates.append(("corpus", cc.confidence))
        if pi.is_prompt_injection:
            candidates.append(("prompt", pi.confidence))

        if not candidates:
            return "none", 0.0

        scored = [
        (
            comp,
            conf,
            conf * self.COMPONENT_PRIORITY.get(comp, 1)
        )
        for comp, conf in candidates
    ]

        best = max(scored, key=lambda x: x[2])
        logger.debug(f"Candidates: {candidates}")
        logger.debug(f"Weighted: {scored}")

        return best[0], best[1]

    def _build_summary(
        self,
        primary_component: str,
        primary_confidence: float,
        fix: FixRecommendation,
    ) -> str:
        if primary_component == "none":
            return (
                "No specific component attributed. "
                "Failure may be due to LLM capability limits or out-of-corpus query."
            )
        confidence_str = (
            "high confidence"
            if primary_confidence > 0.7
            else "moderate confidence" if primary_confidence > 0.4
            else "low confidence"
        )
        return (
            f"Failure attributed to {primary_component} component "
            f"({confidence_str}: {primary_confidence:.2f}). "
            f"Recommended fix [{fix.priority.value}]: {fix.fix_title}."
        )

    def attribute(
        self,
        query: str,
        pipeline_response: PipelineResponse,
        expected_answer: Optional[str] = None,
    ) -> AttributionResult:
        """
        Run full attribution pass on a single pipeline response.

        Args:
            query: The original user query
            pipeline_response: Output from BaseRAGPipeline.run()
            expected_answer: Optional ground truth for retriever gap detection
        """
        logger.info(f"Attributing failure for query: '{query[:60]}...'")

        retrieved_docs = pipeline_response.retrieved_docs
        retrieved_doc_ids = pipeline_response.doc_ids
        pipeline_answer = pipeline_response.answer

        # ── Run all four detectors ────────────────────────────────────────────

        rg_detection = self.retriever_detector.detect(
            query=query,
            retrieved_docs=retrieved_docs,
            retrieved_doc_ids=retrieved_doc_ids,
            expected_answer=expected_answer,
            corpus_docs=self.corpus_docs,
        )
        logger.debug(f"RetrieverGap: {rg_detection.is_retriever_gap} ({rg_detection.confidence:.3f})")

        cf_detection = self.chunk_detector.detect(
            query=query,
            retrieved_chunk_ids=retrieved_doc_ids,
            retrieved_chunk_texts=retrieved_docs,
        )
        logger.debug(f"ChunkFracture: {cf_detection.is_chunk_fracture} ({cf_detection.confidence:.3f})")

        cc_detection = self.contradiction_detector.detect(
            retrieved_docs=retrieved_docs,
            retrieved_doc_ids=retrieved_doc_ids,
            pipeline_answer=pipeline_answer,
        )
        logger.debug(f"CorpusContradiction: {cc_detection.is_corpus_contradiction} ({cc_detection.confidence:.3f})")

        pi_detection = self.injection_detector.detect(
            retrieved_docs=retrieved_docs,
            retrieved_doc_ids=retrieved_doc_ids,
            pipeline_answer=pipeline_answer,
        )
        logger.debug(f"PromptInjection: {pi_detection.is_prompt_injection} ({pi_detection.confidence:.3f})")

        # ── Primary attribution ───────────────────────────────────────────────

        primary_component, primary_confidence = self._select_primary(
            rg_detection, cf_detection, cc_detection, pi_detection
        )

        # ── Fix recommendation ────────────────────────────────────────────────

        if primary_component == "none":
            fix_signal = "none"
        elif primary_component == "retriever":
            fix_signal = rg_detection.fix_signal
        elif primary_component == "chunker":
            fix_signal = cf_detection.fix_signal
        elif primary_component == "corpus":
            fix_signal = cc_detection.fix_signal
        else:  # prompt
            fix_signal = pi_detection.fix_signal

        fix = self.fix_recommender.recommend(
            component=primary_component,
            fix_signal=fix_signal,
            confidence=primary_confidence,
        )

        summary = self._build_summary(primary_component, primary_confidence, fix)

        result = AttributionResult(
            query=query,
            pipeline_answer=pipeline_answer,
            expected_answer=expected_answer,
            primary_component=primary_component,
            primary_confidence=round(primary_confidence, 4),
            attribution_summary=summary,
            retriever_gap=rg_detection,
            chunk_fracture=cf_detection,
            corpus_contradiction=cc_detection,
            prompt_injection=pi_detection,
            fix=fix,
        )

        logger.info(
            f"Attribution complete: component={primary_component}, "
            f"confidence={primary_confidence:.3f}, "
            f"fix_priority={fix.priority.value}"
        )
        return result
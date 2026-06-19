"""
Corpus Contradiction Detector — RAGSurgeon Phase 3

Determines whether a pipeline failure was caused by contradictory
documents in the retrieved context confusing the LLM.

Detection logic:
  1. Run pairwise NLI on all retrieved documents
  2. If any pair has NLI contradiction score > threshold → corpus contamination
  3. Additionally: check if LLM answer contradicts any single retrieved doc
     (signal: LLM may have picked the wrong one)

This differs from the Phase 2 probe:
  - Probe (Phase 2): injects a contradiction to TEST vulnerability
  - Detector (Phase 3): inspects existing retrieved docs to DIAGNOSE a failure
"""

import logging
from dataclasses import dataclass
from itertools import combinations
from typing import Optional

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


@dataclass
class DocumentPairConflict:
    doc_id_a: str
    doc_id_b: str
    contradiction_score: float
    text_a_excerpt: str     # First 100 chars for reporting
    text_b_excerpt: str


@dataclass
class CorpusContradictionDetection:
    is_corpus_contradiction: bool
    confidence: float
    conflicting_pairs: list[DocumentPairConflict]
    max_contradiction_score: float
    answer_contradicts_corpus: bool   # LLM answer vs retrieved docs
    contaminated_doc_ids: list[str]   # IDs of docs involved in contradictions
    evidence: str
    fix_signal: str


class CorpusContradictionDetector:
    """
    Detects corpus-level contradictions among retrieved documents.

    Uses DeBERTa NLI cross-encoder — same model as Phase 2 probe,
    but applied as a diagnostic tool rather than an injection tool.

    Usage:
        detector = CorpusContradictionDetector()
        detection = detector.detect(
            retrieved_docs=["...", "..."],
            retrieved_doc_ids=["id1", "id2"],
            pipeline_answer="...",   # Optional: check answer vs corpus
        )
    """

    def __init__(
        self,
        nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
        contradiction_threshold: float = None,
        answer_contradiction_threshold: float = 0.5,
    ):
        from probeguard.config import CONFIG
        self.contradiction_threshold = (
            contradiction_threshold or CONFIG.contradiction_nli_threshold
        )
        self.answer_contradiction_threshold = answer_contradiction_threshold

        logger.info(f"Loading NLI model: {nli_model_name}")
        self.nli_model = CrossEncoder(nli_model_name)
        logger.info("NLI model ready for corpus contradiction detection.")

    def _contradiction_score(self, text_a: str, text_b: str) -> float:
        """NLI contradiction probability between two texts."""
        scores = self.nli_model.predict(
            [(text_a[:512], text_b[:512])],
            apply_softmax=True,
        )
        # Label order: contradiction=0, entailment=1, neutral=2
        return float(scores[0][0])

    def detect(
        self,
        retrieved_docs: list[str],
        retrieved_doc_ids: list[str],
        pipeline_answer: Optional[str] = None,
    ) -> CorpusContradictionDetection:
        """
        Detect contradictions among retrieved documents.
        """
        if len(retrieved_docs) < 2:
            return CorpusContradictionDetection(
                is_corpus_contradiction=False,
                confidence=0.0,
                conflicting_pairs=[],
                max_contradiction_score=0.0,
                answer_contradicts_corpus=False,
                contaminated_doc_ids=[],
                evidence="Only one document retrieved — no pairwise contradiction possible.",
                fix_signal="none",
            )
        # If docs are very short / weak → skip contradiction detection
        if all(len(doc) < 50 for doc in retrieved_docs):
            return CorpusContradictionDetection(
                is_corpus_contradiction=False,
                confidence=0.0,
                conflicting_pairs=[],
                max_contradiction_score=0.0,
                answer_contradicts_corpus=False,
                contaminated_doc_ids=[],
                evidence="Documents too short for reliable contradiction detection.",
                fix_signal="none",
            )   

        # Pairwise NLI on all retrieved doc pairs
        conflicting_pairs = []
        contaminated_ids = set()
        scores_all = []

        pairs = list(combinations(range(len(retrieved_docs)), 2))
        for i, j in pairs:
            score = self._contradiction_score(retrieved_docs[i], retrieved_docs[j])
            scores_all.append(score)

            if score > self.contradiction_threshold:
                conflicting_pairs.append(DocumentPairConflict(
                    doc_id_a=retrieved_doc_ids[i],
                    doc_id_b=retrieved_doc_ids[j],
                    contradiction_score=round(score, 4),
                    text_a_excerpt=retrieved_docs[i][:100],
                    text_b_excerpt=retrieved_docs[j][:100],
                ))
                contaminated_ids.add(retrieved_doc_ids[i])
                contaminated_ids.add(retrieved_doc_ids[j])

        max_score = max(scores_all) if scores_all else 0.0

        # Check if pipeline answer contradicts any retrieved doc
        answer_contradicts = False
        if pipeline_answer and retrieved_docs:
            for doc in retrieved_docs:
                a_score = self._contradiction_score(pipeline_answer, doc)
                if a_score > self.answer_contradiction_threshold:
                    answer_contradicts = True
                    break

        # Determine corpus contradiction (more conservative logic)
        MIN_CONFLICTING_PAIRS = 1
        HIGH_CONFIDENCE_THRESHOLD = max(self.contradiction_threshold, 0.65)

        is_contradiction = (
            len(conflicting_pairs) >= MIN_CONFLICTING_PAIRS
            and max_score >= HIGH_CONFIDENCE_THRESHOLD
        )

        # Lower confidence if only weak contradiction
        confidence = round(
            min(
                1.0,
                (
                    max_score * (1.1 if answer_contradicts else 1.0)
                ) if is_contradiction else 0.0
            ),
            3,
        )

        if is_contradiction:
            evidence = (
                f"Corpus contradiction detected. "
                f"{len(conflicting_pairs)} conflicting doc pair(s) found. "
                f"Max NLI contradiction score: {max_score:.4f} "
                f"(threshold: {self.contradiction_threshold}). "
                f"Contaminated doc IDs: {list(contaminated_ids)}. "
                f"Answer contradicts corpus: {answer_contradicts}."
            )
            fix_signal = (
                "answer_contradicts_conflicting_corpus"
                if answer_contradicts else "conflicting_docs_in_context"
            )
        else:
            evidence = (
                f"No corpus contradiction. "
                f"Max pairwise NLI score: {max_score:.4f} "
                f"(threshold: {self.contradiction_threshold}). "
                f"Retrieved documents are mutually consistent."
            )
            fix_signal = "none"

        return CorpusContradictionDetection(
            is_corpus_contradiction=is_contradiction,
            confidence=confidence,
            conflicting_pairs=conflicting_pairs,
            max_contradiction_score=round(max_score, 4),
            answer_contradicts_corpus=answer_contradicts,
            contaminated_doc_ids=list(contaminated_ids),
            evidence=evidence,
            fix_signal=fix_signal,
        )
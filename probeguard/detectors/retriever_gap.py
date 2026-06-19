"""
Retriever Gap Detector — RAGSurgeon Phase 3

Determines whether a pipeline failure was caused by the retriever
failing to surface relevant documents for the query.

Detection logic:
  1. Compute semantic overlap between the query and each retrieved document
  2. If max overlap < threshold → retriever failed to find relevant content
  3. Additionally check: if the correct answer text appears in the corpus
     but NOT in retrieved docs → confirmed retriever gap

Attribution evidence:
  - Similarity scores between query and each retrieved doc
  - Whether answer text is findable in corpus at all
  - Which doc_ids contain the answer vs which were retrieved
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from probeguard.config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class RetrieverGapDetection:
    is_retriever_gap: bool
    confidence: float
    max_query_doc_similarity: float
    mean_query_doc_similarity: float
    answer_in_corpus: bool
    answer_in_retrieved: bool
    low_similarity_docs: list[str]
    evidence: str
    fix_signal: str


class RetrieverGapDetector:

    def __init__(
        self,
        similarity_threshold: float = 0.35,
        answer_overlap_threshold: float = 0.3,
    ):
        self.similarity_threshold = similarity_threshold
        self.answer_overlap_threshold = answer_overlap_threshold
        self._model: Optional[SentenceTransformer] = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(CONFIG.embedding_model)
        return self._model

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def _answer_overlap_score(self, answer: str, doc: str) -> float:
        if not answer or not doc:
            return 0.0
        answer_tokens = set(answer.lower().split())
        doc_tokens = set(doc.lower().split())
        if not answer_tokens:
            return 0.0
        overlap = answer_tokens & doc_tokens
        return len(overlap) / len(answer_tokens)

    def detect(
        self,
        query: str,
        retrieved_docs: list[str],
        retrieved_doc_ids: list[str],
        expected_answer: Optional[str] = None,
        corpus_docs: Optional[list[str]] = None,
    ) -> RetrieverGapDetection:

        if not retrieved_docs:
            return RetrieverGapDetection(
                is_retriever_gap=True,
                confidence=1.0,
                max_query_doc_similarity=0.0,
                mean_query_doc_similarity=0.0,
                answer_in_corpus=False,
                answer_in_retrieved=False,
                low_similarity_docs=retrieved_doc_ids,
                evidence="No documents were retrieved at all.",
                fix_signal="empty_retrieval",
            )

        model = self._get_model()
        query_emb = model.encode(query, normalize_embeddings=True)

        similarities = []
        low_sim_ids = []
        for doc, doc_id in zip(retrieved_docs, retrieved_doc_ids):
            doc_emb = model.encode(doc[:512], normalize_embeddings=True)
            sim = self._cosine_similarity(query_emb, doc_emb)
            similarities.append(sim)
            if sim < self.similarity_threshold:
                low_sim_ids.append(doc_id)

        max_sim = float(np.max(similarities))
        mean_sim = float(np.mean(similarities))

        answer_in_retrieved = False
        answer_in_corpus = False

        if expected_answer:
            for doc in retrieved_docs:
                if self._answer_overlap_score(expected_answer, doc) >= self.answer_overlap_threshold:
                    answer_in_retrieved = True
                    break
            if corpus_docs:
                for doc in corpus_docs:
                    if self._answer_overlap_score(expected_answer, doc) >= self.answer_overlap_threshold:
                        answer_in_corpus = True
                        break
            else:
                answer_in_corpus = max_sim > self.similarity_threshold

        # ── ZONE 3: Attribution decision ─────────────────────────────────────
        # ← CHANGED: split is_gap reason into two distinct signals
        is_gap = max_sim < self.similarity_threshold
        forced_gap = False  # ← NEW: tracks corpus-confirmed miss separately

        if expected_answer and not answer_in_retrieved and answer_in_corpus:
            is_gap = True
            forced_gap = True  # ← NEW: strongest evidence — answer provably missed

        # ── ZONE 4: Confidence calculation ───────────────────────────────────
        # ← CHANGED: replaced single formula with branched, always-clamped logic
        if is_gap:
            if forced_gap:
                # Corpus confirms the answer exists but retriever missed it.
                # Floor at 0.6 (strong ground-truth evidence), scale up if sim
                # is also low (double confirmation).
                sim_penalty = max(0.0, (self.similarity_threshold - max_sim)
                                  / self.similarity_threshold)
                raw = 0.6 + 0.4 * sim_penalty          # range: [0.6, 1.0]
            else:
                # Pure similarity gap — scales with severity of shortfall.
                raw = ((self.similarity_threshold - max_sim)
                       / self.similarity_threshold + 0.3)  # range: ~(0.3, 1.3)
            confidence = round(max(0.0, min(1.0, raw)), 3)  # ← NEW: lower clamp
        else:
            # Not a gap: confidence is distance above threshold, inverted.
            confidence = round(max(0.0, min(1.0, 1.0 - max_sim)), 3)

        # ── ZONE 5: Evidence + fix_signal ────────────────────────────────────
        # ← CHANGED: 3-way branch so each case gets a precise, actionable message
        if forced_gap:
            fix_signal = "answer_not_in_retrieved"
            evidence = (
                f"Retriever gap confirmed: answer present in corpus but NOT in "
                f"retrieved docs. Max query-doc similarity: {max_sim:.4f} "
                f"(threshold: {self.similarity_threshold}). "
                f"Low-similarity docs: {low_sim_ids}."
            )
        elif is_gap:
            fix_signal = "low_retrieval_similarity"
            evidence = (
                f"Retriever gap detected via low similarity. "
                f"Max query-doc similarity: {max_sim:.4f} "
                f"(threshold: {self.similarity_threshold}). "
                f"Mean similarity: {mean_sim:.4f}. "
                f"Low-similarity docs: {low_sim_ids}."
            )
        else:
            fix_signal = "none"
            evidence = (
                f"No retriever gap. Max similarity {max_sim:.4f} exceeds "
                f"threshold. Failure likely caused by other components."
            )

        return RetrieverGapDetection(
            is_retriever_gap=is_gap,
            confidence=confidence,
            max_query_doc_similarity=round(max_sim, 4),
            mean_query_doc_similarity=round(mean_sim, 4),
            answer_in_corpus=answer_in_corpus,
            answer_in_retrieved=answer_in_retrieved,
            low_similarity_docs=low_sim_ids,
            evidence=evidence,
            fix_signal=fix_signal,
        )
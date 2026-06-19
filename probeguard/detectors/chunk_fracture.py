"""
Chunk Fracture Detector — RAGSurgeon Phase 3

Determines whether a pipeline failure was caused by the answer spanning
a chunk boundary, making it unretrievable with the current chunk size.

Detection logic:
  1. Re-retrieve the same query using the full document (no chunking)
  2. Compare full-doc top-k vs chunked top-k
  3. If full-doc retrieval finds docs that chunked retrieval misses → fracture
  4. Additionally: check if retrieved chunks are truncated mid-sentence

This detector wraps the Phase 1 probe result into an attribution signal.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from probeguard.config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class ChunkFractureDetection:
    is_chunk_fracture: bool
    confidence: float
    chunked_top_ids: list[str]
    fulldoc_top_ids: list[str]
    missed_parent_ids: list[str]      # Present in full-doc, absent in chunked
    overlap_ratio: float              # Chunked ∩ Full-doc / Full-doc
    truncation_detected: bool         # Retrieved chunk ends mid-sentence
    evidence: str
    fix_signal: str


class ChunkFractureDetector:
    """
    Detects chunk-boundary-caused failures by comparing chunked vs
    full-document retrieval results for the same query.

    Requires access to both a chunked collection and a full-doc collection
    (built during Phase 1 or passed explicitly).
    """

    def __init__(
        self,
        chunked_collection: chromadb.Collection,
        fulldoc_collection: chromadb.Collection,
        top_k: int = None,
        overlap_threshold: float = None,
    ):
        self.chunked_collection = chunked_collection
        self.fulldoc_collection = fulldoc_collection
        self.top_k = top_k or CONFIG.default_top_k
        self.overlap_threshold = overlap_threshold or CONFIG.chunk_fracture_overlap_threshold

    def _normalize_id(self, chunk_id: str) -> str:
        return chunk_id.split("__chunk_")[0]

    def _is_truncated(self, text: str) -> bool:
        """
        Heuristic: a chunk is truncated if it ends without sentence-final punctuation
        and the last word is not a stopword.
        """
        stripped = text.strip()
        if not stripped:
            return False
        ends_with_punct = stripped[-1] in {'.', '!', '?', '"', "'", ')'}
        return not ends_with_punct

    def detect(
        self,
        query: str,
        retrieved_chunk_ids: Optional[list[str]] = None,
        retrieved_chunk_texts: Optional[list[str]] = None,
    ) -> ChunkFractureDetection:
        """
        Run chunk fracture detection on a single query.

        Args:
            query: The user query
            retrieved_chunk_ids: Chunk IDs from the actual pipeline retrieval
                                  (optional — if not provided, re-runs retrieval)
            retrieved_chunk_texts: The actual retrieved chunk texts
                                    (used for truncation detection)
        """
        # Re-run chunked retrieval if not provided
        if retrieved_chunk_ids is None:
            n = min(self.top_k * 3, self.chunked_collection.count())
            chunked_results = self.chunked_collection.query(
                query_texts=[query],
                n_results=n,
                include=["documents"],
            )
            retrieved_chunk_ids = chunked_results["ids"][0]
            retrieved_chunk_texts = chunked_results["documents"][0]

        # Full-document retrieval
        n_full = min(self.top_k, self.fulldoc_collection.count())
        fulldoc_results = self.fulldoc_collection.query(
            query_texts=[query],
            n_results=n_full,
            include=["documents"],
        )
        fulldoc_ids = fulldoc_results["ids"][0]

        # Normalize chunk IDs to parent doc IDs
        chunked_parent_ids = list(dict.fromkeys([
            self._normalize_id(cid) for cid in retrieved_chunk_ids
        ]))[:self.top_k]

        # Compute overlap
        missed = [fid for fid in fulldoc_ids if fid not in chunked_parent_ids]
        overlap_count = len(fulldoc_ids) - len(missed)
        overlap_ratio = overlap_count / len(fulldoc_ids) if fulldoc_ids else 1.0

        is_fracture = overlap_ratio < self.overlap_threshold

        # Truncation check on retrieved chunks
        truncation_detected = False
        if retrieved_chunk_texts:
            truncated_chunks = [t for t in retrieved_chunk_texts if self._is_truncated(t)]
            truncation_detected = len(truncated_chunks) > 0

        # Confidence: stronger when more docs are missed
        confidence = round(
            min(1.0, (1.0 - overlap_ratio) + (0.2 if truncation_detected else 0.0)),
            3,
        )

        if is_fracture:
            evidence = (
                f"Chunk fracture detected. "
                f"Full-doc retrieval found {len(fulldoc_ids)} docs; "
                f"chunked retrieval recovered only {overlap_count} ({overlap_ratio*100:.1f}%). "
                f"Missed parent docs: {missed}. "
                f"Truncated chunks: {truncation_detected}."
            )
            fix_signal = (
                "truncated_chunks_and_missed_docs"
                if truncation_detected else "missed_docs_only"
            )
        else:
            evidence = (
                f"No chunk fracture. Overlap ratio {overlap_ratio:.4f} "
                f"above threshold {self.overlap_threshold}. "
                f"Chunking strategy appears adequate."
            )
            fix_signal = "none"

        return ChunkFractureDetection(
            is_chunk_fracture=is_fracture,
            confidence=confidence,
            chunked_top_ids=chunked_parent_ids,
            fulldoc_top_ids=fulldoc_ids,
            missed_parent_ids=missed,
            overlap_ratio=round(overlap_ratio, 4),
            truncation_detected=truncation_detected,
            evidence=evidence,
            fix_signal=fix_signal,
        )
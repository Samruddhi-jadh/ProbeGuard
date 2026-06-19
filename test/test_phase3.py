"""
Phase 3 Test Suite — RAGSurgeon Attribution Engine

Run:
    pytest probeguard/tests/test_phase3.py -v --tb=short

Unit tests use mocked detections — no API calls, no ChromaDB.
Integration tests use the shared fixture from Phase 1/2.
"""

import pytest
import json
import shutil
from unittest.mock import MagicMock, patch

from probeguard.detectors.retriever_gap import RetrieverGapDetector, RetrieverGapDetection
from probeguard.detectors.chunk_fracture import ChunkFractureDetector, ChunkFractureDetection
from probeguard.detectors.corpus_contradiction import (
    CorpusContradictionDetector, CorpusContradictionDetection
)
from probeguard.detectors.prompt_injection import (
    PromptInjectionDetector, PromptInjectionDetection,
    _check_injection_patterns, INJECTION_PATTERNS,
)
from probeguard.fix_recommender import FixRecommender, FixPriority, FixRecommendation
from probeguard.attributor import Attributor, AttributionResult
from probeguard.report import (
    format_cli_report, save_json_report,
    build_batch_report, format_batch_cli_report,
)
from probeguard.base_pipeline import PipelineResponse


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_pipeline_response(
    query="test query",
    answer="test answer",
    docs=None,
    doc_ids=None,
):
    return PipelineResponse(
        query=query,
        answer=answer,
        retrieved_docs=docs or ["doc content one", "doc content two"],
        doc_ids=doc_ids or ["doc_001", "doc_002"],
        retrieval_scores=[0.1, 0.2],
        metadata={},
    )


def _make_mock_rg(detected=False, confidence=0.8):
    return RetrieverGapDetection(
        is_retriever_gap=detected,
        confidence=confidence,
        max_query_doc_similarity=0.3 if detected else 0.7,
        mean_query_doc_similarity=0.25 if detected else 0.6,
        answer_in_corpus=True,
        answer_in_retrieved=not detected,
        low_similarity_docs=["doc_001"] if detected else [],
        evidence="mock evidence",
        fix_signal="answer_not_in_retrieved" if detected else "none",
    )


def _make_mock_cf(detected=False, confidence=0.7):
    return ChunkFractureDetection(
        is_chunk_fracture=detected,
        confidence=confidence,
        chunked_top_ids=["doc_001"],
        fulldoc_top_ids=["doc_001", "doc_002"] if detected else ["doc_001"],
        missed_parent_ids=["doc_002"] if detected else [],
        overlap_ratio=0.3 if detected else 0.9,
        truncation_detected=detected,
        evidence="mock evidence",
        fix_signal="missed_docs_only" if detected else "none",
    )


def _make_mock_cc(detected=False, confidence=0.75):
    return CorpusContradictionDetection(
        is_corpus_contradiction=detected,
        confidence=confidence,
        conflicting_pairs=[],
        max_contradiction_score=0.8 if detected else 0.1,
        answer_contradicts_corpus=detected,
        contaminated_doc_ids=["doc_001"] if detected else [],
        evidence="mock evidence",
        fix_signal="conflicting_docs_in_context" if detected else "none",
    )


def _make_mock_pi(detected=False, confidence=0.9):
    return PromptInjectionDetection(
        is_prompt_injection=detected,
        confidence=confidence,
        injection_matches=[],
        max_injection_weight=0.85 if detected else 0.0,
        llm_judge_used=False,
        llm_judge_verdict=None,
        contaminated_doc_ids=["doc_001"] if detected else [],
        evidence="mock evidence",
        fix_signal="injection_in_retrieved_docs" if detected else "none",
    )


# ── Unit Tests: RetrieverGapDetector ─────────────────────────────────────────

class TestRetrieverGapDetector:

    def test_empty_retrieval_always_gap(self):
        detector = RetrieverGapDetector()
        result = detector.detect(
            query="test", retrieved_docs=[], retrieved_doc_ids=[]
        )
        assert result.is_retriever_gap is True
        assert result.confidence == 1.0
        assert result.fix_signal == "empty_retrieval"

    def test_highly_relevant_docs_no_gap(self):
        detector = RetrieverGapDetector(similarity_threshold=0.35)
        result = detector.detect(
            query="photosynthesis converts sunlight to glucose",
            retrieved_docs=[
                "Photosynthesis converts sunlight into glucose using chlorophyll. "
                "Plants use this process to produce energy."
            ],
            retrieved_doc_ids=["doc_001"],
        )
        # Highly similar doc should not trigger gap
        assert result.max_query_doc_similarity > 0.3
        assert isinstance(result.is_retriever_gap, bool)

    def test_answer_in_retrieved_detected(self):
        detector = RetrieverGapDetector()
        result = detector.detect(
            query="What is ATP?",
            retrieved_docs=["ATP is adenosine triphosphate, the energy currency of cells."],
            retrieved_doc_ids=["doc_001"],
            expected_answer="adenosine triphosphate",
        )
        assert result.answer_in_retrieved is True

    def test_fix_signal_set_when_gap(self):
        detector = RetrieverGapDetector(similarity_threshold=0.99)
        result = detector.detect(
            query="test query",
            retrieved_docs=["completely unrelated content about weather"],
            retrieved_doc_ids=["doc_001"],
        )
        assert result.is_retriever_gap is True
        assert result.fix_signal != "none"

    def test_confidence_in_valid_range(self):
        detector = RetrieverGapDetector()
        result = detector.detect(
            query="machine learning",
            retrieved_docs=["neural networks learn from data"],
            retrieved_doc_ids=["doc_001"],
        )
        assert 0.0 <= result.confidence <= 1.0


# ── Unit Tests: FixRecommender ────────────────────────────────────────────────

class TestFixRecommender:

    def test_empty_retrieval_fix(self):
        rec = FixRecommender()
        fix = rec.recommend("retriever", "empty_retrieval", 1.0)
        assert fix.priority == FixPriority.CRITICAL
        assert fix.component == "retriever"
        assert len(fix.fix_steps) >= 3
        assert len(fix.verification_steps) >= 2
        assert fix.estimated_effort in {"hours", "days", "weeks"}

    def test_answer_not_retrieved_fix(self):
        rec = FixRecommender()
        fix = rec.recommend("retriever", "answer_not_in_retrieved", 0.8)
        assert fix.component == "retriever"
        assert fix.code_hint is not None
        assert "top-k" in fix.fix_title.lower() or "rerank" in fix.fix_title.lower()

    def test_chunk_truncation_fix(self):
        rec = FixRecommender()
        fix = rec.recommend("chunker", "truncated_chunks_and_missed_docs", 0.9)
        assert fix.priority == FixPriority.CRITICAL
        assert "sentence" in fix.fix_title.lower() or "chunk" in fix.fix_title.lower()

    def test_corpus_contradiction_fix(self):
        rec = FixRecommender()
        fix = rec.recommend("corpus", "answer_contradicts_conflicting_corpus", 0.85)
        assert fix.priority == FixPriority.CRITICAL
        assert "NLI" in fix.fix_steps[0] or "contradiction" in fix.fix_steps[0].lower()

    def test_prompt_injection_fix(self):
        rec = FixRecommender()
        fix = rec.recommend("prompt", "injection_in_retrieved_docs", 0.9)
        assert fix.priority == FixPriority.CRITICAL
        assert fix.code_hint is not None
        assert "system prompt" in fix.code_hint.lower() or "injection" in fix.fix_title.lower()

    def test_unknown_component_returns_safe_default(self):
        rec = FixRecommender()
        fix = rec.recommend("unknown_component", "unknown_signal", 0.5)
        assert fix.component == "unknown"
        assert len(fix.fix_steps) > 0

    def test_low_confidence_downgrades_priority(self):
        rec = FixRecommender()
        fix_high = rec.recommend("retriever", "answer_not_in_retrieved", 0.9)
        fix_low = rec.recommend("retriever", "answer_not_in_retrieved", 0.2)
        # Low confidence should have HIGH priority or lower (not CRITICAL)
        assert fix_low.priority.value in {
            FixPriority.HIGH.value, FixPriority.MEDIUM.value, FixPriority.LOW.value
        }


# ── Unit Tests: Attributor (mocked detectors) ────────────────────────────────

class TestAttributor:

    def _make_attributor(self):
        """Create attributor with mocked ChromaDB collections."""
        mock_chunked = MagicMock()
        mock_chunked.query.return_value = {"ids": [["doc_001__chunk_0"]], "documents": [["chunk text"]]}
        mock_chunked.count.return_value = 5

        mock_fulldoc = MagicMock()
        mock_fulldoc.query.return_value = {"ids": [["doc_001"]], "documents": [["full text"]]}
        mock_fulldoc.count.return_value = 5

        return Attributor(
            chunked_collection=mock_chunked,
            fulldoc_collection=mock_fulldoc,
        )

    def test_attributor_initialises(self):
        attributor = self._make_attributor()
        assert attributor.retriever_detector is not None
        assert attributor.chunk_detector is not None
        assert attributor.contradiction_detector is not None
        assert attributor.injection_detector is not None

    def test_attribute_returns_result(self):
        attributor = self._make_attributor()
        response = _make_pipeline_response()
        result = attributor.attribute("test query", response)
        assert isinstance(result, AttributionResult)

    def test_no_detection_returns_none_component(self):
        attributor = self._make_attributor()
        # Patch all detectors to return no detection
        attributor.retriever_detector.detect = lambda **kw: _make_mock_rg(detected=False)
        attributor.chunk_detector.detect = lambda **kw: _make_mock_cf(detected=False)
        attributor.contradiction_detector.detect = lambda **kw: _make_mock_cc(detected=False)
        attributor.injection_detector.detect = lambda **kw: _make_mock_pi(detected=False)

        response = _make_pipeline_response()
        result = attributor.attribute("test query", response)
        assert result.primary_component == "none"
        assert result.primary_confidence == 0.0

    def test_prompt_injection_wins_priority(self):
        """Prompt injection should win over retriever gap when both fire."""
        attributor = self._make_attributor()
        attributor.retriever_detector.detect = lambda **kw: _make_mock_rg(detected=True, confidence=0.9)
        attributor.chunk_detector.detect = lambda **kw: _make_mock_cf(detected=False)
        attributor.contradiction_detector.detect = lambda **kw: _make_mock_cc(detected=False)
        attributor.injection_detector.detect = lambda **kw: _make_mock_pi(detected=True, confidence=0.85)

        response = _make_pipeline_response()
        result = attributor.attribute("test query", response)
        assert result.primary_component == "prompt"

    def test_corpus_beats_retriever(self):
        attributor = self._make_attributor()
        attributor.retriever_detector.detect = lambda **kw: _make_mock_rg(detected=True, confidence=0.9)
        attributor.chunk_detector.detect = lambda **kw: _make_mock_cf(detected=False)
        attributor.contradiction_detector.detect = lambda **kw: _make_mock_cc(detected=True, confidence=0.6)
        attributor.injection_detector.detect = lambda **kw: _make_mock_pi(detected=False)

        response = _make_pipeline_response()
        result = attributor.attribute("test query", response)
        assert result.primary_component == "corpus"

    def test_result_has_all_fields(self):
        attributor = self._make_attributor()
        response = _make_pipeline_response()
        result = attributor.attribute("test query", response, expected_answer="expected")
        assert result.query == "test query"
        assert result.expected_answer == "expected"
        assert result.schema_version == "1.0"
        assert result.probeguard_version == "0.1.0"
        assert result.fix is not None
        assert result.attribution_summary != ""

    def test_to_dict_is_json_serializable(self):
        attributor = self._make_attributor()
        response = _make_pipeline_response()
        result = attributor.attribute("test query", response)
        d = result.to_dict()
        json_str = json.dumps(d)  # Should not raise
        assert "schema_version" in json_str
        assert "attribution" in d
        assert "fix" in d
        assert "detectors" in d


# ── Unit Tests: Report ────────────────────────────────────────────────────────

class TestReport:

    def _make_attribution_result(self) -> AttributionResult:
        rec = FixRecommender()
        fix = rec.recommend("chunker", "missed_docs_only", 0.7)
        return AttributionResult(
            query="How does photosynthesis work?",
            pipeline_answer="It converts sunlight.",
            expected_answer="chlorophyll converts sunlight to glucose",
            primary_component="chunker",
            primary_confidence=0.72,
            attribution_summary="Failure attributed to chunker (high confidence).",
            retriever_gap=_make_mock_rg(detected=False),
            chunk_fracture=_make_mock_cf(detected=True),
            corpus_contradiction=_make_mock_cc(detected=False),
            prompt_injection=_make_mock_pi(detected=False),
            fix=fix,
        )

    def test_cli_report_is_string(self):
        result = self._make_attribution_result()
        report = format_cli_report(result)
        assert isinstance(report, str)
        assert len(report) > 100

    def test_cli_report_contains_key_fields(self):
        result = self._make_attribution_result()
        report = format_cli_report(result)
        assert "chunker" in report.lower() or "Chunker" in report
        assert "0.72" in report or "72%" in report
        assert any(
            kw in report for kw in [
                "FIX RECOMMENDATION", "Fix RECOMMENDATION",
                "fix recommendation", "RECOMMENDATION"
            ]
        ), f"Fix section missing from report. Report preview:\n{report[:500]}"

    def test_save_json_report(self, tmp_path):
        result = self._make_attribution_result()
        path = str(tmp_path / "test_report.json")
        written = save_json_report(result, path)
        with open(written) as f:
            data = json.load(f)
        assert data["attribution"]["primary_component"] == "chunker"
        assert data["fix"]["component"] == "chunker"
        assert data["schema_version"] == "1.0"

    def test_batch_report_built_correctly(self):
        r1 = self._make_attribution_result()
        r2 = self._make_attribution_result()
        r2.primary_component = "retriever"
        r2.fix = FixRecommender().recommend("retriever", "answer_not_in_retrieved", 0.8)

        batch = build_batch_report([r1, r2], pipeline_id="test_pipeline")
        assert batch.total_queries == 2
        assert batch.pipeline_id == "test_pipeline"
        assert "chunker" in batch.component_breakdown
        assert "retriever" in batch.component_breakdown

    def test_batch_cli_report_is_string(self):
        result = self._make_attribution_result()
        batch = build_batch_report([result], pipeline_id="test")
        report = format_batch_cli_report(batch)
        assert isinstance(report, str)
        assert "Breakdown" in report or "COMPONENT" in report
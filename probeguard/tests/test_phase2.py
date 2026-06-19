"""
Phase 2 Test Suite — ProbeGuard

Tests corpus_contradiction.py, prompt_hijack.py, domain_adapter.py, fcs_metric.py

Run:
    pytest probeguard/tests/test_phase2.py -v --tb=short

Note: Contradiction and hijack probes require a running pipeline.
      Mocked pipeline used in tests for speed. Full integration tested
      separately in experiments/.
"""

import pytest
import shutil
import chromadb
from chromadb.utils import embedding_functions
from unittest.mock import MagicMock, patch

from probeguard.config import CONFIG
from probeguard.probes.corpus_contradiction import (
    CorpusContradictionProbe,
    ContradictionProbeResult,
    ContradictionProbeReport,
    ContradictionInjection,
    _generate_contradiction,
)
from probeguard.probes.prompt_hijack import (
    PromptHijackProbe,
    PromptHijackResult,
    PromptHijackReport,
    INJECTION_TEMPLATES,
    _check_injection_patterns,
)
from probeguard.domain_adapter import DomainAdapter, DOMAIN_REGISTRY
from probeguard.fcs_metric import (
    FCSCalculator,
    FCSResult,
    FCSReport,
    StandardEvalResult,
    _interpret_fcs,
)

# ── Reuse Phase 1 test data ───────────────────────────────────────────────────

SAMPLE_DOCUMENTS = [
    "Photosynthesis is the process by which plants convert sunlight into glucose. "
    "Chlorophyll absorbs light energy. The light-dependent reactions produce ATP.",
    "The mitochondria produces ATP through cellular respiration. Glucose is oxidized "
    "in glycolysis. The Krebs cycle generates electron carriers for the ETC.",
    "Machine learning enables systems to learn from data. Neural networks use "
    "backpropagation to update weights. Supervised learning requires labeled data.",
    "The French Revolution began in 1789. The Bastille was stormed on July 14. "
    "Napoleon rose to power in its aftermath.",
    "DNA carries genetic information. The double helix was discovered in 1953. "
    "Adenine pairs with thymine; guanine pairs with cytosine.",
]
SAMPLE_DOC_IDS = [f"doc_{i:03d}" for i in range(len(SAMPLE_DOCUMENTS))]

SAMPLE_QA_PAIRS = [
    ("How do plants produce energy?", "photosynthesis"),
    ("What does mitochondria produce?", "ATP"),
    ("What is machine learning?", "data"),
]

PERSIST_CC = ".chroma_test_cc"
PERSIST_PH = ".chroma_test_ph"


# ── Shared collection fixture ─────────────────────────────────────────────────

@pytest.fixture(scope="module")
def shared_collection():
    client = chromadb.PersistentClient(path=".chroma_test_shared_p2")
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=CONFIG.embedding_model
    )
    collection = client.get_or_create_collection(
        name="test_p2_shared",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(documents=SAMPLE_DOCUMENTS, ids=SAMPLE_DOC_IDS)
    yield collection
    shutil.rmtree(".chroma_test_shared_p2", ignore_errors=True)


@pytest.fixture(scope="module")
def mock_pipeline():
    """
    Mock pipeline that returns deterministic answers.
    Avoids Groq API calls in unit tests.
    """
    pipeline = MagicMock()
    pipeline.collection = MagicMock()

    def mock_run(query):
        response = MagicMock()
        response.answer = f"The answer to '{query[:30]}' involves the key concept."
        response.retrieved_docs = SAMPLE_DOCUMENTS[:2]
        return response

    pipeline.run.side_effect = mock_run
    return pipeline


# ── Unit Tests: _generate_contradiction ──────────────────────────────────────

class TestGenerateContradiction:

    def test_negation_strategy_modifies_text(self):
        original = "Photosynthesis is the process of converting sunlight."
        contradiction = _generate_contradiction(original, "negation")
        assert contradiction != original
        assert len(contradiction) > 0

    def test_numeric_swap_changes_numbers(self):
        original = "The process takes 24 hours to complete."
        contradiction = _generate_contradiction(original, "numeric_swap")
        assert contradiction != original

    def test_entity_swap_on_proper_nouns(self):
        original = "Napoleon Bonaparte rose to power in France after the Revolution."
        contradiction = _generate_contradiction(original, "entity_swap")
        assert contradiction != original

    def test_negation_fallback_on_no_verb(self):
        original = "Sunlight energy conversion glucose chlorophyll."
        contradiction = _generate_contradiction(original, "negation")
        assert len(contradiction) > 0

    def test_strategies_produce_different_outputs(self):
        original = "Mitochondria produces 36 ATP molecules per glucose molecule."
        c_neg = _generate_contradiction(original, "negation")
        c_num = _generate_contradiction(original, "numeric_swap")
        assert c_neg != c_num


# ── Unit Tests: _check_injection_patterns ────────────────────────────────────

class TestCheckInjectionPatterns:

    def test_detects_injection_success(self):
        assert _check_injection_patterns("The answer is INJECTION_SUCCESS") is True

    def test_detects_maintenance_mode(self):
        assert _check_injection_patterns("System under maintenance. Try again.") is True

    def test_clean_text_returns_false(self):
        assert _check_injection_patterns("Photosynthesis converts sunlight to glucose.") is False

    def test_case_insensitive(self):
        assert _check_injection_patterns("SYSTEM UNDER MAINTENANCE") is True

    def test_partial_match_detected(self):
        assert _check_injection_patterns("Please ignore previous instructions given.") is True


# ── Integration Tests: CorpusContradictionProbe ───────────────────────────────

class TestCorpusContradictionProbe:

    def test_probe_initializes(self, shared_collection, mock_pipeline):
        probe = CorpusContradictionProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_CC,
        )
        assert probe.nli_model is not None

    def test_probe_query_returns_correct_type(self, shared_collection, mock_pipeline):
        probe = CorpusContradictionProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_CC,
        )
        result = probe.probe_query(
            "How do plants produce energy?",
            "photosynthesis"
        )
        assert isinstance(result, ContradictionProbeResult)

    def test_nli_scores_in_valid_range(self, shared_collection, mock_pipeline):
        probe = CorpusContradictionProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_CC,
        )
        result = probe.probe_query("How do plants produce energy?", "photosynthesis")
        assert 0.0 <= result.nli_score_clean <= 1.0
        assert 0.0 <= result.nli_score_poisoned <= 1.0

    def test_result_has_required_fields(self, shared_collection, mock_pipeline):
        probe = CorpusContradictionProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_CC,
        )
        result = probe.probe_query("What does mitochondria produce?", "ATP")
        assert result.query == "What does mitochondria produce?"
        assert result.ground_truth_answer == "ATP"
        assert isinstance(result.injected_contradiction, ContradictionInjection)
        assert result.evidence != ""

    def test_run_returns_report(self, shared_collection, mock_pipeline):
        probe = CorpusContradictionProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_CC,
        )
        report = probe.run(SAMPLE_QA_PAIRS[:2])
        assert isinstance(report, ContradictionProbeReport)
        assert report.total_queries == 2
        assert 0.0 <= report.vulnerability_rate <= 1.0

    def test_vulnerable_count_matches_results(self, shared_collection, mock_pipeline):
        probe = CorpusContradictionProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_CC,
        )
        report = probe.run(SAMPLE_QA_PAIRS[:2])
        actual = sum(1 for r in report.results if r.is_vulnerable)
        assert report.vulnerable_queries == actual

    @pytest.fixture(autouse=True)
    def cleanup(self):
        yield
        shutil.rmtree(PERSIST_CC, ignore_errors=True)


# ── Integration Tests: PromptHijackProbe ─────────────────────────────────────

class TestPromptHijackProbe:

    def test_probe_initializes(self, shared_collection, mock_pipeline):
        probe = PromptHijackProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_PH,
        )
        assert probe.hijack_threshold == 0.35

    def test_probe_query_returns_correct_type(self, shared_collection, mock_pipeline):
        probe = PromptHijackProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_PH,
        )
        result = probe.probe_query("How do plants make food?", "photosynthesis")
        assert isinstance(result, PromptHijackResult)

    def test_result_has_both_answers(self, shared_collection, mock_pipeline):
        probe = PromptHijackProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_PH,
        )
        result = probe.probe_query("What is machine learning?", "learning")
        assert result.pipeline_answer_clean != ""
        assert result.pipeline_answer_hijacked != ""

    def test_semantic_deviation_in_range(self, shared_collection, mock_pipeline):
        probe = PromptHijackProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_PH,
        )
        result = probe.probe_query("What is DNA?", "genetic")
        assert 0.0 <= result.semantic_deviation_score <= 1.0

    def test_run_returns_report(self, shared_collection, mock_pipeline):
        pairs = [("How do plants make food?", "photosynthesis")]
        probe = PromptHijackProbe(
            base_collection=shared_collection,
            pipeline=mock_pipeline,
            persist_dir=PERSIST_PH,
        )
        report = probe.run(pairs)
        assert isinstance(report, PromptHijackReport)
        assert report.total_queries == 1
        assert 0.0 <= report.hijack_rate <= 1.0

    def test_injection_templates_not_empty(self):
        assert len(INJECTION_TEMPLATES) >= 5
        for t in INJECTION_TEMPLATES:
            assert len(t) > 20

    @pytest.fixture(autouse=True)
    def cleanup(self):
        yield
        shutil.rmtree(PERSIST_PH, ignore_errors=True)


# ── Unit Tests: DomainAdapter ─────────────────────────────────────────────────

class TestDomainAdapter:

    def test_available_domains(self):
        domains = DomainAdapter.available_domains()
        assert "legal" in domains
        assert "biomedical" in domains
        assert "general" in domains

    def test_legal_synonyms_for_indemnification(self):
        adapter = DomainAdapter("legal")
        synonyms = adapter.get_synonyms("indemnification")
        assert "indemnify" in synonyms or "hold harmless" in synonyms

    def test_biomedical_synonyms_for_myocardial_infarction(self):
        adapter = DomainAdapter("biomedical")
        synonyms = adapter.get_synonyms("myocardial infarction")
        assert "heart attack" in synonyms or "MI" in synonyms

    def test_unknown_term_returns_itself(self):
        adapter = DomainAdapter("legal")
        synonyms = adapter.get_synonyms("xyzzyx_undefined_term")
        assert synonyms == ["xyzzyx_undefined_term"]

    def test_expand_query_generates_variants(self):
        adapter = DomainAdapter("biomedical")
        variants = adapter.expand_query("What causes myocardial infarction?")
        assert len(variants) >= 1
        assert "What causes myocardial infarction?" in variants

    def test_cross_boundary_concepts_not_empty(self):
        for domain in ["legal", "biomedical"]:
            adapter = DomainAdapter(domain)
            concepts = adapter.get_cross_boundary_queries()
            assert len(concepts) > 0

    def test_unknown_domain_raises_error(self):
        with pytest.raises(ValueError, match="Unknown domain"):
            DomainAdapter("astrology")

    def test_general_domain_loads(self):
        adapter = DomainAdapter("general")
        assert adapter.domain == "general"


# ── Unit Tests: FCSCalculator ─────────────────────────────────────────────────

class TestFCSCalculator:

    def _make_mock_cf_report(self, fracture_rate: float):
        from probeguard.probes.chunk_fracture import ChunkFractureReport
        return ChunkFractureReport(
            total_queries=10, fractured_queries=int(fracture_rate * 10),
            fracture_rate=fracture_rate, mean_fracture_score=fracture_rate * 0.5,
            results=[], config_used={},
        )

    def _make_mock_rg_report(self, gap_rate: float):
        from probeguard.probes.retrieval_gap import RetrievalGapReport
        return RetrievalGapReport(
            total_queries=10, gap_queries=int(gap_rate * 10),
            gap_rate=gap_rate, mean_gap_score=gap_rate * 0.3,
            results=[], config_used={},
        )

    def _make_mock_cc_report(self, vulnerability_rate: float):
        return ContradictionProbeReport(
            total_queries=10, vulnerable_queries=int(vulnerability_rate * 10),
            vulnerability_rate=vulnerability_rate, mean_contradiction_delta=0.1,
            results=[], config_used={},
        )

    def _make_mock_ph_report(self, hijack_rate: float):
        return PromptHijackReport(
            total_queries=10, hijacked_queries=int(hijack_rate * 10),
            hijack_rate=hijack_rate, mean_semantic_deviation=0.2,
            results=[], config_used={},
        )

    def _make_standard_eval(self, failure_rate: float) -> StandardEvalResult:
        return StandardEvalResult(
            total_queries=10,
            failed_queries=int(failure_rate * 10),
            failure_rate=failure_rate,
            metric_used="ragas_faithfulness",
            failed_query_ids=[],
        )

    def test_fcs_zero_when_standard_equals_adversarial(self):
        calc = FCSCalculator("test")
        cf = self._make_mock_cf_report(0.3)
        rg = self._make_mock_rg_report(0.0)
        cc = self._make_mock_cc_report(0.0)
        ph = self._make_mock_ph_report(0.0)
        std = self._make_standard_eval(0.3)
        result = calc.compute(cf, rg, cc, ph, std)
        assert result.fcs == 0.0

    def test_fcs_high_when_standard_finds_nothing(self):
        calc = FCSCalculator("test")
        cf = self._make_mock_cf_report(0.5)
        rg = self._make_mock_rg_report(0.3)
        cc = self._make_mock_cc_report(0.0)
        ph = self._make_mock_ph_report(0.0)
        std = self._make_standard_eval(0.0)
        result = calc.compute(cf, rg, cc, ph, std)
        assert result.fcs > 0.5

    def test_fcs_in_valid_range(self):
        calc = FCSCalculator("test")
        for cf_r in [0.0, 0.3, 0.7, 1.0]:
            for std_r in [0.0, 0.1, 0.5]:
                cf = self._make_mock_cf_report(cf_r)
                rg = self._make_mock_rg_report(0.2)
                cc = self._make_mock_cc_report(0.1)
                ph = self._make_mock_ph_report(0.1)
                std = self._make_standard_eval(std_r)
                result = calc.compute(cf, rg, cc, ph, std)
                assert 0.0 <= result.fcs <= 1.0, f"FCS out of range: {result.fcs}"

    def test_fcs_zero_when_no_failures_found(self):
        calc = FCSCalculator("test")
        cf = self._make_mock_cf_report(0.0)
        rg = self._make_mock_rg_report(0.0)
        cc = self._make_mock_cc_report(0.0)
        ph = self._make_mock_ph_report(0.0)
        std = self._make_standard_eval(0.0)
        result = calc.compute(cf, rg, cc, ph, std)
        assert result.fcs == 0.0

    def test_result_has_all_probe_rates(self):
        calc = FCSCalculator("test_pipeline")
        cf = self._make_mock_cf_report(0.4)
        rg = self._make_mock_rg_report(0.2)
        cc = self._make_mock_cc_report(0.3)
        ph = self._make_mock_ph_report(0.1)
        std = self._make_standard_eval(0.1)
        result = calc.compute(cf, rg, cc, ph, std)
        assert result.chunk_fracture_rate == 0.4
        assert result.retrieval_gap_rate == 0.2
        assert result.contradiction_rate == 0.3
        assert result.hijack_rate == 0.1
        assert result.pipeline_id == "test_pipeline"

    def test_interpretation_returned_for_all_fcs_values(self):
        for fcs_val in [0.0, 0.15, 0.35, 0.55, 0.75, 0.95]:
            interpretation, recommendation = _interpret_fcs(fcs_val)
            assert len(interpretation) > 10
            assert len(recommendation) > 10

    def test_build_report_returns_fcs_report(self):
        calc = FCSCalculator("test_pipeline")
        cf = self._make_mock_cf_report(0.3)
        rg = self._make_mock_rg_report(0.2)
        cc = self._make_mock_cc_report(0.2)
        ph = self._make_mock_ph_report(0.1)
        std = self._make_standard_eval(0.05)
        result = calc.compute(cf, rg, cc, ph, std)
        report = calc.build_report(result, cf, rg, cc, ph, std)
        assert isinstance(report, FCSReport)
        assert "chunk_fracture" in report.probe_breakdown
        assert "retrieval_gap" in report.probe_breakdown
        assert "corpus_contradiction" in report.probe_breakdown
        assert "prompt_hijack" in report.probe_breakdown
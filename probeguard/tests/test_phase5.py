"""
Phase 5 Test Suite — Benchmark Experiments

Tests base_experiment.py and results_analyzer.py.
Individual experiments are tested via smoke tests (not unit tests)
because they require network access for dataset downloads.

Run:
    pytest probeguard/tests/test_phase5.py -v --tb=short
"""

import json
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch


# ── Unit Tests: base_experiment.py ────────────────────────────────────────────

class TestStandardMetrics:

    def test_exact_match_identical(self):
        from probeguard.experiments.base_experiment import exact_match_score
        assert exact_match_score("Paris", "Paris") == 1.0

    def test_exact_match_normalised(self):
        from probeguard.experiments.base_experiment import exact_match_score
        assert exact_match_score("the Paris", "Paris") == 1.0

    def test_exact_match_different(self):
        from probeguard.experiments.base_experiment import exact_match_score
        assert exact_match_score("London", "Paris") == 0.0

    def test_exact_match_case_insensitive(self):
        from probeguard.experiments.base_experiment import exact_match_score
        assert exact_match_score("PARIS", "paris") == 1.0

    def test_rouge_l_identical(self):
        from probeguard.experiments.base_experiment import rouge_l_score
        score = rouge_l_score("photosynthesis converts sunlight",
                              "photosynthesis converts sunlight")
        assert score == pytest.approx(1.0, abs=0.01)

    def test_rouge_l_partial(self):
        from probeguard.experiments.base_experiment import rouge_l_score
        score = rouge_l_score("photosynthesis uses light", "photosynthesis converts sunlight")
        assert 0.0 < score < 1.0

    def test_rouge_l_empty_strings(self):
        from probeguard.experiments.base_experiment import rouge_l_score
        score = rouge_l_score("", "")
        assert score == 0.0

    def test_token_f1_identical(self):
        from probeguard.experiments.base_experiment import token_f1_score
        assert token_f1_score("ATP energy", "ATP energy") == pytest.approx(1.0)

    def test_token_f1_partial_overlap(self):
        from probeguard.experiments.base_experiment import token_f1_score
        score = token_f1_score("ATP is energy", "ATP cellular energy")
        assert 0.0 < score < 1.0

    def test_token_f1_no_overlap(self):
        from probeguard.experiments.base_experiment import token_f1_score
        assert token_f1_score("photosynthesis", "mitochondria") == 0.0


class TestExperimentResult:

    def test_to_table_row_has_required_columns(self):
        from probeguard.experiments.base_experiment import ExperimentResult
        result = ExperimentResult(
            experiment_name="test",
            dataset="TestDataset",
            pipeline_id="test_pipeline",
            n_documents=100,
            n_queries=20,
            standard_failure_rate=0.25,
            standard_metric="rouge_l",
            adversarial_failure_rate=0.55,
            fcs=0.65,
            chunk_fracture_rate=0.40,
            retrieval_gap_rate=0.30,
            contradiction_rate=0.20,
            hijack_rate=0.10,
            improvement_percent=120.0,
            missed_failure_fraction=0.65,
        )
        row = result.to_table_row()
        required = ["Dataset", "Pipeline", "FCS", "Std Fail%",
                    "Adv Fail%", "CF%", "RG%", "CC%", "PH%", "Improvement%"]
        for col in required:
            assert col in row, f"Missing column: {col}"

    def test_table_row_values_are_strings(self):
        from probeguard.experiments.base_experiment import ExperimentResult
        result = ExperimentResult(
            experiment_name="test",
            dataset="Test",
            pipeline_id="p",
            n_documents=50,
            n_queries=10,
            standard_failure_rate=0.2,
            standard_metric="rouge_l",
            adversarial_failure_rate=0.5,
            fcs=0.6,
            chunk_fracture_rate=0.3,
            retrieval_gap_rate=0.2,
            contradiction_rate=0.1,
            hijack_rate=0.1,
            improvement_percent=150.0,
            missed_failure_fraction=0.6,
        )
        row = result.to_table_row()
        for k, v in row.items():
            assert isinstance(v, str), f"Column {k} value is not string: {v}"


class TestSeedReproducibility:

    def test_set_seed_is_callable(self):
        from probeguard.experiments.base_experiment import set_seed
        set_seed(42)  # Should not raise

    def test_same_seed_same_random(self):
        import random
        from probeguard.experiments.base_experiment import set_seed
        set_seed(42)
        a = random.random()
        set_seed(42)
        b = random.random()
        assert a == pytest.approx(b)


# ── Unit Tests: results_analyzer.py ──────────────────────────────────────────

class TestResultsAnalyzer:

    def _make_fake_results(self) -> list[dict]:
        templates = [
            ("HotpotQA", "hotpotqa_pipeline", 0.25, 0.68, 0.63),
            ("TriviaQA", "triviaqa_pipeline", 0.22, 0.58, 0.62),
            ("MS-MARCO", "msmarco_pipeline", 0.30, 0.58, 0.48),
            ("CUAD (Legal)", "legal_pipeline", 0.28, 0.72, 0.61),
            ("PubMedQA (Biomedical)", "biomedical_pipeline", 0.35, 0.70, 0.50),
        ]
        results = []
        for dataset, pid, std, adv, fcs in templates:
            results.append({
                "dataset": dataset,
                "pipeline_id": pid,
                "n_documents": 500,
                "n_queries": 100,
                "standard_failure_rate": std,
                "adversarial_failure_rate": adv,
                "fcs": fcs,
                "chunk_fracture_rate": 0.35,
                "retrieval_gap_rate": 0.28,
                "contradiction_rate": 0.20,
                "hijack_rate": 0.15,
                "improvement_percent": round((adv - std) / std * 100, 1),
            })
        return results

    def test_build_table1_has_all_rows(self):
        from probeguard.experiments.results_analyzer import build_table1
        results = self._make_fake_results()
        rows = build_table1(results)
        assert len(rows) == 5

    def test_build_table1_fcs_values(self):
        from probeguard.experiments.results_analyzer import build_table1
        results = self._make_fake_results()
        rows = build_table1(results)
        for row in rows:
            assert 0.0 <= row["FCS"] <= 1.0

    def test_summary_stats_mean_fcs(self):
        from probeguard.experiments.results_analyzer import build_table1, compute_summary_stats
        results = self._make_fake_results()
        rows = build_table1(results)
        stats = compute_summary_stats(rows)
        assert "mean_fcs" in stats
        assert 0.0 < stats["mean_fcs"] < 1.0

    def test_claim_adversarial_finds_more_passes(self):
        from probeguard.experiments.results_analyzer import build_table1, validate_claims
        results = self._make_fake_results()
        rows = build_table1(results)
        claims = validate_claims(rows)
        assert claims["adversarial_finds_more_failures"]["passed"] is True

    def test_latex_table_generated(self):
        from probeguard.experiments.results_analyzer import build_table1, generate_latex_table
        results = self._make_fake_results()
        rows = build_table1(results)
        latex = generate_latex_table(rows)
        assert "\\begin{table}" in latex
        assert "\\toprule" in latex
        assert "HotpotQA" in latex

    def test_save_csv(self, tmp_path):
        from probeguard.experiments.results_analyzer import build_table1, save_csv
        results = self._make_fake_results()
        rows = build_table1(results)
        path = str(tmp_path / "table1.csv")
        save_csv(rows, path)
        assert Path(path).exists()
        with open(path) as f:
            content = f.read()
        assert "Dataset" in content
        assert "FCS" in content

    def test_load_results_missing_dir(self, tmp_path):
        from probeguard.experiments.results_analyzer import load_results
        results = load_results(str(tmp_path / "nonexistent"))
        assert results == []

    def test_load_results_from_files(self, tmp_path):
        from probeguard.experiments.results_analyzer import load_results, EXPERIMENT_FILES
        fake = {"dataset": "HotpotQA", "fcs": 0.65}
        (tmp_path / "hotpotqa_results.json").write_text(json.dumps(fake))
        results = load_results(str(tmp_path))
        assert len(results) == 1
        assert results[0]["dataset"] == "HotpotQA"


# ── Smoke Tests: Synthetic data experiments (no network) ─────────────────────

class TestSyntheticExperiments:

    def test_triviaqa_synthetic_fallback(self):
        import shutil
        from probeguard.experiments.triviaqa_eval import TriviaQAExperiment

        exp = TriviaQAExperiment(
            n_docs=15, n_queries=5,
            results_dir="/tmp/probeguard_test_triviaqa",
        )
        docs, ids, pairs = exp._synthetic_fallback()
        assert len(docs) >= 5
        assert len(ids) == len(docs)
        assert len(pairs) >= 5
        for q, a in pairs:
            assert isinstance(q, str) and len(q) > 5
            assert isinstance(a, str) and len(a) > 1
        shutil.rmtree("/tmp/probeguard_test_triviaqa", ignore_errors=True)

    def test_msmarco_synthetic_fallback(self):
        import shutil
        from probeguard.experiments.msmarco_eval import MSMARCOExperiment

        exp = MSMARCOExperiment(
            n_docs=15, n_queries=5,
            results_dir="/tmp/probeguard_test_msmarco",
        )
        docs, ids, pairs = exp._synthetic_fallback()
        assert len(docs) >= 5
        assert len(pairs) >= 5
        shutil.rmtree("/tmp/probeguard_test_msmarco", ignore_errors=True)

    def test_legal_synthetic_corpus(self):
        import shutil
        from probeguard.experiments.legal_corpus_eval import LegalCorpusExperiment

        exp = LegalCorpusExperiment(
            n_docs=15, n_queries=5,
            results_dir="/tmp/probeguard_test_legal",
        )
        docs, ids, pairs = exp._synthetic_legal_corpus()
        assert len(docs) >= 5
        assert len(pairs) >= 5
        # Legal docs should contain legal terminology
        legal_terms = ["indemnif", "force majeure", "govern", "confidential",
                       "terminat", "liabilit"]
        corpus_text = " ".join(docs).lower()
        found = [t for t in legal_terms if t in corpus_text]
        assert len(found) >= 3, f"Expected legal terms, found: {found}"
        shutil.rmtree("/tmp/probeguard_test_legal", ignore_errors=True)

    def test_biomedical_synthetic_corpus(self):
        import shutil
        from probeguard.experiments.biomedical_corpus_eval import BiomedicalCorpusExperiment

        exp = BiomedicalCorpusExperiment(
            n_docs=15, n_queries=5,
            results_dir="/tmp/probeguard_test_biomedical",
        )
        docs, ids, pairs = exp._synthetic_biomedical_corpus()
        assert len(docs) >= 5
        assert len(pairs) >= 5
        bio_terms = ["myocardial", "hypertension", "diabetes", "warfarin", "penicillin"]
        corpus_text = " ".join(docs).lower()
        found = [t for t in bio_terms if t in corpus_text]
        assert len(found) >= 3, f"Expected biomedical terms, found: {found}"
        shutil.rmtree("/tmp/probeguard_test_biomedical", ignore_errors=True)
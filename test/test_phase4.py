"""
Phase 4 Test Suite — Integrations, CLI, Core API

Run:
    pytest probeguard/tests/test_phase4.py -v --tb=short

All tests use mocks — no real LangChain/LlamaIndex install required.
"""

import json
import sys
import shutil
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from probeguard.core import ProbeGuard, EvaluationReport
from probeguard.base_pipeline import BaseRAGPipeline, PipelineResponse
from probeguard.fcs_metric import StandardEvalResult


# ── Shared fixtures ───────────────────────────────────────────────────────────

SAMPLE_DOCS = [
    "Photosynthesis converts sunlight into glucose using chlorophyll.",
    "Mitochondria produce ATP through cellular respiration.",
    "Machine learning systems learn patterns from labeled training data.",
    "DNA carries genetic information in the double helix structure.",
    "The French Revolution began in 1789 with the storming of the Bastille.",
]
SAMPLE_IDS = [f"doc_{i:03d}" for i in range(len(SAMPLE_DOCS))]
SAMPLE_QUERIES = [
    "How do plants make food?",
    "What produces energy in cells?",
    "How do machines learn?",
]
SAMPLE_QA = [(q, "") for q in SAMPLE_QUERIES]


@pytest.fixture
def mock_pipeline():
    pipeline = MagicMock(spec=BaseRAGPipeline)
    pipeline.collection = MagicMock()
    pipeline.collection.count.return_value = 5
    pipeline.collection.get.return_value = {
        "ids": SAMPLE_IDS,
        "documents": SAMPLE_DOCS,
        "metadatas": [{"source": i} for i in SAMPLE_IDS],
    }
    pipeline.collection.query.return_value = {
        "ids": [SAMPLE_IDS[:2]],
        "documents": [SAMPLE_DOCS[:2]],
        "distances": [[0.1, 0.2]],
        "metadatas": [[{"source": "doc_000"}, {"source": "doc_001"}]],
    }
    pipeline.run.return_value.answer = "This is a mock answer for testing purposes."
    pipeline.copy_with_collection.return_value.run.return_value.answer = (
        "This is a mock hijacked answer for testing purposes."
    )
    def mock_run(query):
        return PipelineResponse(
            query=query,
            answer=f"Answer to: {query[:30]}",
            retrieved_docs=SAMPLE_DOCS[:2],
            doc_ids=SAMPLE_IDS[:2],
            retrieval_scores=[0.1, 0.2],
            metadata={},
        )
    pipeline.run.side_effect = mock_run
    pipeline.ingest.return_value = len(SAMPLE_DOCS)
    return pipeline


# ── Unit Tests: EvaluationReport ─────────────────────────────────────────────

class TestEvaluationReport:

    def _make_report(self) -> EvaluationReport:
        from probeguard.probes.chunk_fracture import ChunkFractureReport
        from probeguard.probes.retrieval_gap import RetrievalGapReport
        from probeguard.probes.corpus_contradiction import ContradictionProbeReport
        from probeguard.probes.prompt_hijack import PromptHijackReport
        from probeguard.fcs_metric import FCSCalculator

        cf = ChunkFractureReport(5, 2, 0.4, 0.3, [], {})
        rg = RetrievalGapReport(5, 1, 0.2, 0.2, [], {})
        cc = ContradictionProbeReport(5, 1, 0.2, 0.1, [], {})
        ph = PromptHijackReport(
        total_queries=5,
        hijacked_queries=0,
        hijack_rate=0.0,
        mean_semantic_deviation=0.1,
        mean_baseline_variance=0.02,   # ADD — new field
        results=[],
        config_used={},
    )
        std = StandardEvalResult(5, 0, 0.0, "test_metric", [])

        calc = FCSCalculator("test_pipeline")
        fcs_result = calc.compute(cf, rg, cc, ph, std)
        fcs_report = calc.build_report(fcs_result, cf, rg, cc, ph, std)

        from probeguard.report import build_batch_report
        batch = build_batch_report([], "test_pipeline")

        return EvaluationReport(
            pipeline_id="test_pipeline",
            fcs_report=fcs_report,
            attribution_results=[],
            batch_report=batch,
        )

    def test_summary_returns_string(self):
        report = self._make_report()
        summary = report.summary()
        assert isinstance(summary, str)
        assert "test_pipeline" in summary
        assert "FCS" in summary

    def test_to_dict_has_required_keys(self):
        report = self._make_report()
        d = report.to_dict()
        assert "pipeline_id" in d
        assert "fcs" in d
        assert "probe_breakdown" in d
        assert "recommendation" in d

    def test_save_writes_json(self, tmp_path):
        report = self._make_report()
        path = str(tmp_path / "report.json")
        written = report.save(path)
        assert Path(written).exists()
        with open(written) as f:
            data = json.load(f)
        assert data["pipeline_id"] == "test_pipeline"


# ── Unit Tests: ProbeGuard Core ───────────────────────────────────────────────

class TestProbeGuardCore:

    def test_raises_if_not_ingested(self, mock_pipeline):
        pg = ProbeGuard(mock_pipeline, pipeline_id="test")
        with pytest.raises(RuntimeError, match="No documents ingested"):
            pg.probe(SAMPLE_QUERIES)

    def test_ingest_returns_self(self, mock_pipeline):
        pg = ProbeGuard(mock_pipeline, pipeline_id="test",
                        persist_dir=".test_pg_core")
        result = pg.ingest(SAMPLE_DOCS, SAMPLE_IDS)
        assert result is pg
        shutil.rmtree(".test_pg_core", ignore_errors=True)
        shutil.rmtree(".test_pg_core_cf", ignore_errors=True)

    def test_ingest_sets_ingested_flag(self, mock_pipeline):
        pg = ProbeGuard(mock_pipeline, pipeline_id="test",
                        persist_dir=".test_pg_flag")
        assert pg._ingested is False
        pg.ingest(SAMPLE_DOCS, SAMPLE_IDS)
        assert pg._ingested is True
        shutil.rmtree(".test_pg_flag", ignore_errors=True)
        shutil.rmtree(".test_pg_flag_cf", ignore_errors=True)

    def test_pipeline_id_propagates(self, mock_pipeline):
        pg = ProbeGuard(mock_pipeline, pipeline_id="my_unique_pipeline")
        assert pg.pipeline_id == "my_unique_pipeline"


# ── Unit Tests: LangChain Plugin ──────────────────────────────────────────────

class TestLangChainPlugin:

    def test_adapter_wraps_chain(self):
        from probeguard.integrations.langchain_plugin import (
            _LangChainPipelineAdapter, LangChainProbeGuard
        )

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {"result": "test answer"}

        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = [
            MagicMock(
                page_content="doc content",
                metadata={"id": "doc_001"},
            )
        ]

        adapter = _LangChainPipelineAdapter(mock_chain, mock_vs, top_k=3)
        response = adapter.run("test query")

        assert isinstance(response, PipelineResponse)
        assert response.answer == "test answer"
        assert response.metadata["framework"] == "langchain"
        mock_vs.similarity_search.assert_called_once_with("test query", k=3)

        shutil.rmtree(".probeguard_langchain", ignore_errors=True)

    def test_langchainprobeguard_initialises(self):
        from probeguard.integrations.langchain_plugin import LangChainProbeGuard

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {"result": "answer"}
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = []

        pg = LangChainProbeGuard(
            chain=mock_chain,
            vectorstore=mock_vs,
            pipeline_id="lc_test",
        )
        assert pg.pipeline_id == "lc_test"
        shutil.rmtree(".probeguard_langchain", ignore_errors=True)
        shutil.rmtree(".probeguard_lc_cache", ignore_errors=True)
        shutil.rmtree(".probeguard_lc_cache_cf", ignore_errors=True)

    def test_adapter_handles_chain_error(self):
        from probeguard.integrations.langchain_plugin import _LangChainPipelineAdapter

        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = Exception("Chain failure")

        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = []

        adapter = _LangChainPipelineAdapter(mock_chain, mock_vs)
        response = adapter.run("test query")
        assert "Error" in response.answer
        shutil.rmtree(".probeguard_langchain", ignore_errors=True)

    def test_adapter_ingest(self):
        from probeguard.integrations.langchain_plugin import _LangChainPipelineAdapter

        mock_chain = MagicMock()
        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = []

        adapter = _LangChainPipelineAdapter(mock_chain, mock_vs)
        count = adapter.ingest(SAMPLE_DOCS, SAMPLE_IDS)
        assert count == len(SAMPLE_DOCS)
        shutil.rmtree(".probeguard_langchain", ignore_errors=True)


# ── Unit Tests: LlamaIndex Plugin ────────────────────────────────────────────

class TestLlamaIndexPlugin:

    def test_adapter_wraps_query_engine(self):
        from probeguard.integrations.llamaindex_plugin import _LlamaIndexPipelineAdapter

        mock_qe = MagicMock()
        mock_response = MagicMock()
        mock_response.__str__ = lambda self: "LlamaIndex answer"
        mock_response.source_nodes = []
        mock_qe.query.return_value = mock_response

        adapter = _LlamaIndexPipelineAdapter(mock_qe, top_k=3)
        response = adapter.run("test query")

        assert isinstance(response, PipelineResponse)
        assert response.answer == "LlamaIndex answer"
        assert response.metadata["framework"] == "llamaindex"
        shutil.rmtree(".probeguard_llamaindex", ignore_errors=True)

    def test_adapter_extracts_source_nodes(self):
        from probeguard.integrations.llamaindex_plugin import _LlamaIndexPipelineAdapter

        mock_node = MagicMock()
        mock_node.node.text = "source text"
        mock_node.node.node_id = "node_001"
        mock_node.score = 0.85

        mock_response = MagicMock()
        mock_response.__str__ = lambda self: "answer"
        mock_response.source_nodes = [mock_node]

        mock_qe = MagicMock()
        mock_qe.query.return_value = mock_response

        adapter = _LlamaIndexPipelineAdapter(mock_qe)
        response = adapter.run("test query")

        assert "source text" in response.retrieved_docs
        assert "node_001" in response.doc_ids
        assert response.retrieval_scores[0] == 0.85
        shutil.rmtree(".probeguard_llamaindex", ignore_errors=True)

    def test_llamaindexprobeguard_initialises(self):
        from probeguard.integrations.llamaindex_plugin import LlamaIndexProbeGuard

        mock_qe = MagicMock()
        pg = LlamaIndexProbeGuard(mock_qe, pipeline_id="li_test")
        assert pg.pipeline_id == "li_test"
        shutil.rmtree(".probeguard_llamaindex", ignore_errors=True)
        shutil.rmtree(".probeguard_li_cache", ignore_errors=True)
        shutil.rmtree(".probeguard_li_cache_cf", ignore_errors=True)

    def test_adapter_handles_query_failure(self):
        from probeguard.integrations.llamaindex_plugin import _LlamaIndexPipelineAdapter

        mock_qe = MagicMock()
        mock_qe.query.side_effect = Exception("Index error")

        adapter = _LlamaIndexPipelineAdapter(mock_qe)
        response = adapter.run("failing query")
        assert "Error" in response.answer
        shutil.rmtree(".probeguard_llamaindex", ignore_errors=True)


# ── Unit Tests: CLI ───────────────────────────────────────────────────────────

class TestCLI:

    def test_cli_help_exits_zero(self):
        from probeguard.cli import _build_parser
        parser = _build_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--help"])
        assert exc.value.code == 0

    def test_cli_version(self):
        from probeguard.cli import _build_parser
        parser = _build_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--version"])
        assert exc.value.code == 0

    def test_load_corpus_txt(self, tmp_path):
        from probeguard.cli import _load_corpus
        p = tmp_path / "corpus.txt"
        p.write_text("Document one\nDocument two\nDocument three\n")
        docs, ids = _load_corpus(str(p))
        assert len(docs) == 3
        assert docs[0] == "Document one"
        assert ids[0] == "doc_000000"

    def test_load_corpus_jsonl(self, tmp_path):
        from probeguard.cli import _load_corpus
        import json
        p = tmp_path / "corpus.jsonl"
        p.write_text(
            json.dumps({"id": "d1", "text": "First document"}) + "\n" +
            json.dumps({"id": "d2", "text": "Second document"}) + "\n"
        )
        docs, ids = _load_corpus(str(p))
        assert len(docs) == 2
        assert ids[0] == "d1"
        assert docs[1] == "Second document"

    def test_load_queries_plain(self, tmp_path):
        from probeguard.cli import _load_queries
        p = tmp_path / "queries.txt"
        p.write_text("Query one\nQuery two\n# this is a comment\nQuery three\n")
        queries, qa = _load_queries(str(p))
        assert len(queries) == 3
        assert "Query one" in queries
        assert "# this is a comment" not in queries

    def test_load_queries_tsv(self, tmp_path):
        from probeguard.cli import _load_queries
        p = tmp_path / "queries.txt"
        p.write_text("How does ATP work?\tadenosine triphosphate\nWhat is DNA?\tdeoxyribonucleic acid\n")
        queries, qa = _load_queries(str(p))
        assert queries[0] == "How does ATP work?"
        assert qa[0][1] == "adenosine triphosphate"

    def test_load_corpus_missing_file(self):
        from probeguard.cli import _load_corpus
        with pytest.raises(FileNotFoundError):
            _load_corpus("/nonexistent/path/corpus.txt")

    def test_load_corpus_unsupported_format(self, tmp_path):
        from probeguard.cli import _load_corpus
        p = tmp_path / "corpus.csv"
        p.write_text("col1,col2\n")
        with pytest.raises(ValueError, match="Unsupported corpus format"):
            _load_corpus(str(p))

    def test_report_command_missing_file(self):
        from probeguard.cli import _cmd_report
        args = MagicMock()
        args.path = "/nonexistent/report.json"
        exit_code = _cmd_report(args)
        assert exit_code == 1

    def test_report_command_valid_file(self, tmp_path):
        from probeguard.cli import _cmd_report
        p = tmp_path / "report.json"
        p.write_text(json.dumps({
            "pipeline_id": "test",
            "fcs": 0.45,
            "adversarial_failure_rate": 0.6,
            "standard_failure_rate": 0.1,
            "probe_breakdown": {
                "chunk_fracture": {"rate": 0.3},
                "retrieval_gap": {"rate": 0.2},
            },
            "recommendation": "Fix chunking strategy.",
        }))
        args = MagicMock()
        args.path = str(p)
        exit_code = _cmd_report(args)
        assert exit_code == 0


# ── Integration Tests: Public API surface ────────────────────────────────────

class TestPublicAPI:

    def test_imports_work(self):
        from probeguard import (
            ProbeGuard, Attributor, FCSCalculator,
            StandardEvalResult, BaseRAGPipeline, __version__
        )
        assert __version__ == "0.1.0"

    def test_integrations_import(self):
        from probeguard.integrations import (
            LangChainProbeGuard, LlamaIndexProbeGuard
        )
        assert LangChainProbeGuard is not None
        assert LlamaIndexProbeGuard is not None

    def test_probeguard_class_has_api(self):
        from probeguard import ProbeGuard
        assert hasattr(ProbeGuard, "ingest")
        assert hasattr(ProbeGuard, "evaluate")
        assert hasattr(ProbeGuard, "diagnose")
        assert hasattr(ProbeGuard, "probe")
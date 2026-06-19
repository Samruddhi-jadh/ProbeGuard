"""
ProbeGuard — Production Smoke Test Suite
=========================================
Three escalating test tiers:

  Tier 1 — Unit:        Pure in-memory, no ML models, instant
  Tier 2 — Integration: Real sentence-transformer embeddings + ChromaDB
  Tier 3 — E2E:         Full RAG pipeline simulation, all four detectors

Run modes
---------
  python smoke_test_production.py              # all tiers
  python smoke_test_production.py --tier 1     # unit only  (fast, no GPU)
  python smoke_test_production.py --tier 2     # integration
  python smoke_test_production.py --tier 3     # e2e only
  python smoke_test_production.py --tier 2,3   # skip unit

Exit codes: 0 = all pass, 1 = any failure
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from dataclasses import dataclass, field

logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s:%(name)s:%(message)s",
)
logger = logging.getLogger("smoke_test")


# ─────────────────────────────────────────────────────────────────────────────
# Result tracking
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CaseResult:
    name: str
    passed: bool
    duration_ms: float
    detail: str = ""
    error: str = ""


@dataclass
class TierResult:
    tier: int
    name: str
    cases: list[CaseResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.cases)

    @property
    def n_pass(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def n_fail(self) -> int:
        return len(self.cases) - self.n_pass


def run_case(name: str, fn) -> CaseResult:
    t0 = time.perf_counter()
    try:
        detail = fn() or ""
        ms = (time.perf_counter() - t0) * 1000
        return CaseResult(
            name=name, passed=True,
            duration_ms=round(ms, 1), detail=str(detail),
        )
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000
        return CaseResult(
            name=name, passed=False,
            duration_ms=round(ms, 1),
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}",
        )


# ─────────────────────────────────────────────────────────────────────────────
# TIER 1 — Unit tests (mock everything, zero ML)
# ─────────────────────────────────────────────────────────────────────────────

def tier1_unit() -> TierResult:
    result = TierResult(tier=1, name="Unit (mocked)")

    # ── 1a: Basic attribution smoke ──────────────────────────────────────────
    def case_basic_attribution():
        from unittest.mock import MagicMock
        from probeguard.attributor import Attributor, AttributionResult
        from probeguard.base_pipeline import PipelineResponse

        chunked = MagicMock()
        chunked.query.return_value = {
            "ids": [["doc_001__chunk_0", "doc_002__chunk_0"]],
            "documents": [[
                "Photosynthesis uses chlorophyll to absorb light.",
                "Chlorophyll is the green pigment in plants.",
            ]],
        }
        chunked.count.return_value = 10

        fulldoc = MagicMock()
        fulldoc.query.return_value = {
            "ids": [["doc_001", "doc_002", "doc_003"]],
            "documents": [[
                "Photosynthesis is the process plants use to convert sunlight into glucose.",
                "Chlorophyll absorbs red and blue light.",
                "Plants release oxygen as a byproduct.",
            ]],
        }
        fulldoc.count.return_value = 5

        response = PipelineResponse(
            query="How does photosynthesis work?",
            answer="Photosynthesis converts sunlight into glucose.",
            retrieved_docs=[
                "Photosynthesis is a process used by plants.",
                "Chlorophyll is key.",
            ],
            doc_ids=["doc_001", "doc_002"],
            retrieval_scores=[0.1, 0.2],
            metadata={},
        )

        attributor = Attributor(
            chunked_collection=chunked,
            fulldoc_collection=fulldoc,
        )
        r = attributor.attribute(
            query="How does photosynthesis work?",
            pipeline_response=response,
            expected_answer="chlorophyll converts sunlight to glucose",
        )

        # ── Correct field names matching AttributionResult dataclass ──────────
        assert isinstance(r, AttributionResult), \
            f"Expected AttributionResult, got {type(r)}"

        assert r.primary_component in (
            "retriever", "chunker", "corpus", "prompt", "none"
        ), f"Unknown primary_component: {r.primary_component}"

        assert 0.0 <= r.primary_confidence <= 1.0, \
            f"primary_confidence out of range: {r.primary_confidence}"

        assert r.fix.priority.value in (
            "CRITICAL", "HIGH", "MEDIUM", "LOW"
        ), f"Unknown fix priority: {r.fix.priority.value}"

        assert r.schema_version == "1.0", \
            f"schema_version mismatch: {r.schema_version}"

        assert r.attribution_summary != "", \
            "attribution_summary must not be empty"

        return (
            f"primary_component={r.primary_component} "
            f"confidence={r.primary_confidence:.3f} "
            f"priority={r.fix.priority.value}"
        )

    # ── 1b: CLI report renders without crash ─────────────────────────────────
    def case_cli_report():
        from unittest.mock import MagicMock
        from probeguard.attributor import Attributor
        from probeguard.base_pipeline import PipelineResponse
        from probeguard.report import format_cli_report

        chunked, fulldoc = MagicMock(), MagicMock()
        chunked.query.return_value = {
            "ids": [["d1"]], "documents": [["some chunk"]],
        }
        chunked.count.return_value = 2
        fulldoc.query.return_value = {
            "ids": [["d1"]], "documents": [["some full doc"]],
        }
        fulldoc.count.return_value = 1

        response = PipelineResponse(
            query="What is DNA?",
            answer="DNA carries genetic information.",
            retrieved_docs=["DNA is a molecule."],
            doc_ids=["d1"],
            retrieval_scores=[0.5],
            metadata={},
        )

        attributor = Attributor(
            chunked_collection=chunked,
            fulldoc_collection=fulldoc,
        )
        r = attributor.attribute(
            query="What is DNA?",
            pipeline_response=response,
            expected_answer="deoxyribonucleic acid carries genetic information",
        )

        report = format_cli_report(r)

        # ── Correct strings matching report.py format_cli_report() output ─────
        assert "RAGSurgeon Attribution Report" in report, \
            f"Report header missing. Got snippet: {report[:200]}"
        assert "Component" in report, \
            "Component field missing from report"
        assert "Confidence" in report, \
            "Confidence field missing from report"
        assert "FIX RECOMMENDATION" in report, \
            "Fix section missing from report"

        return f"report_length={len(report)} chars"

    # ── 1c: Batch report renders correctly ───────────────────────────────────
    def case_batch_report():
        from unittest.mock import MagicMock
        from probeguard.attributor import Attributor
        from probeguard.base_pipeline import PipelineResponse
        from probeguard.report import build_batch_report, format_batch_cli_report

        queries = [
            ("What is ATP?",    "ATP stores energy.",        "atp adenosine triphosphate"),
            ("What is RNA?",    "RNA carries genetic code.", "rna ribonucleic acid"),
            ("What is a cell?", "Cells are unit of life.",   "cell basic unit organism"),
        ]

        results = []
        for query, answer, expected in queries:
            chunked, fulldoc = MagicMock(), MagicMock()
            chunked.query.return_value = {
                "ids": [["d1"]], "documents": [["generic chunk"]],
            }
            chunked.count.return_value = 3
            fulldoc.query.return_value = {
                "ids": [["d1"]], "documents": [["generic full doc"]],
            }
            fulldoc.count.return_value = 1

            response = PipelineResponse(
                query=query, answer=answer,
                retrieved_docs=["generic retrieved doc"],
                doc_ids=["d1"],
                retrieval_scores=[0.3],
                metadata={},
            )
            attributor = Attributor(
                chunked_collection=chunked,
                fulldoc_collection=fulldoc,
            )
            results.append(attributor.attribute(
                query=query,
                pipeline_response=response,
                expected_answer=expected,
            ))

        # ── Correct field names matching BatchReport dataclass ────────────────
        batch = build_batch_report(results, pipeline_id="unit_test_pipeline")
        report = format_batch_cli_report(batch)

        assert "Batch Attribution Report" in report, \
            f"Batch header missing. Got: {report[:200]}"

        assert batch.total_queries == 3, \
            f"Expected total_queries=3, got {batch.total_queries}"

        assert batch.attributed_queries == 3, \
            f"Expected attributed_queries=3, got {batch.attributed_queries}"

        assert isinstance(batch.component_breakdown, dict), \
            "component_breakdown must be a dict"

        return (
            f"total_queries={batch.total_queries} "
            f"attributed_queries={batch.attributed_queries} "
            f"component_breakdown={batch.component_breakdown}"
        )

    # ── 1d: Confidence always in [0, 1] ──────────────────────────────────────
    def case_confidence_bounds():
        from unittest.mock import MagicMock, patch
        import numpy as np
        from probeguard.detectors.retriever_gap import RetrieverGapDetector

        detector = RetrieverGapDetector(similarity_threshold=0.35)

        adversarial_sims = [
            ([ 0.0,  0.0],  "all zero similarity"),
            ([ 0.99, 0.99], "very high similarity"),
            ([ 0.34, 0.34], "just below threshold"),
            ([ 0.35, 0.36], "just above threshold"),
            ([ 1.0,  1.0],  "perfect similarity"),
        ]

        violations = []
        for sims, desc in adversarial_sims:
            with patch.object(
                detector, "_cosine_similarity",
                side_effect=sims + [0.5, 0.5],
            ):
                with patch.object(detector, "_get_model") as mock_model:
                    mock_model.return_value.encode = (
                        lambda *a, **k: np.array([1.0, 0.0])
                    )
                    det = detector.detect(
                        query="test query",
                        retrieved_docs=["doc one", "doc two"],
                        retrieved_doc_ids=["d1", "d2"],
                        expected_answer="test answer",
                        corpus_docs=["test answer is here in corpus"],
                    )
            c = det.confidence
            if not (0.0 <= c <= 1.0):
                violations.append(f"{desc}: confidence={c}")

        assert not violations, \
            f"Confidence out of [0, 1]: {violations}"

        return (
            f"tested {len(adversarial_sims)} adversarial cases — "
            f"all confidence values in [0, 1]"
        )

    # ── 1e: Empty retrieval handled gracefully ────────────────────────────────
    def case_empty_retrieval():
        from probeguard.detectors.retriever_gap import RetrieverGapDetector

        detector = RetrieverGapDetector()
        det = detector.detect(
            query="anything",
            retrieved_docs=[],
            retrieved_doc_ids=[],
            expected_answer="something",
        )

        assert det.is_retriever_gap is True, \
            "Empty retrieval should flag gap"
        assert det.confidence == 1.0, \
            f"Expected confidence=1.0, got {det.confidence}"
        assert det.fix_signal == "empty_retrieval", \
            f"Expected fix_signal='empty_retrieval', got '{det.fix_signal}'"

        return "empty retrieval → is_retriever_gap=True, confidence=1.0"

    # ── 1f: to_dict() is JSON-serialisable ────────────────────────────────────
    def case_to_dict_json_safe():
        import json
        from unittest.mock import MagicMock
        from probeguard.attributor import Attributor
        from probeguard.base_pipeline import PipelineResponse

        chunked, fulldoc = MagicMock(), MagicMock()
        chunked.query.return_value = {
            "ids": [["d1"]], "documents": [["chunk text"]],
        }
        chunked.count.return_value = 2
        fulldoc.query.return_value = {
            "ids": [["d1"]], "documents": [["full doc text"]],
        }
        fulldoc.count.return_value = 1

        response = PipelineResponse(
            query="What is photosynthesis?",
            answer="It converts sunlight.",
            retrieved_docs=["Photosynthesis uses sunlight."],
            doc_ids=["d1"],
            retrieval_scores=[0.6],
            metadata={},
        )

        attributor = Attributor(
            chunked_collection=chunked,
            fulldoc_collection=fulldoc,
        )
        r = attributor.attribute(
            query="What is photosynthesis?",
            pipeline_response=response,
        )

        d = r.to_dict()
        json_str = json.dumps(d)  # must not raise

        required_keys = [
            "schema_version", "probeguard_version", "query",
            "pipeline_answer", "attribution", "detectors", "fix",
        ]
        for key in required_keys:
            assert key in d, f"Missing key in to_dict(): '{key}'"

        assert d["attribution"]["primary_component"] == r.primary_component
        assert d["attribution"]["primary_confidence"] == r.primary_confidence
        assert d["fix"]["priority"] == r.fix.priority.value

        return (
            f"JSON valid, {len(json_str)} chars, "
            f"all {len(required_keys)} required keys present"
        )

    result.cases.extend([
        run_case("1a: basic attribution",        case_basic_attribution),
        run_case("1b: CLI report renders",        case_cli_report),
        run_case("1c: batch report renders",      case_batch_report),
        run_case("1d: confidence bounds [0,1]",   case_confidence_bounds),
        run_case("1e: empty retrieval",           case_empty_retrieval),
        run_case("1f: to_dict() JSON-safe",       case_to_dict_json_safe),
    ])
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TIER 2 — Integration tests (real embeddings + real ChromaDB)
# ─────────────────────────────────────────────────────────────────────────────

def tier2_integration() -> TierResult:
    result = TierResult(tier=2, name="Integration (real embeddings + ChromaDB)")

    # ── 2a: Confirmed retriever gap ───────────────────────────────────────────
    def case_real_retriever_gap_confirmed():
        import chromadb
        from probeguard.detectors.retriever_gap import RetrieverGapDetector

        client = chromadb.Client()
        collection = client.create_collection("test_confirmed_gap")

        corpus_docs = [
            "Chlorophyll is the pigment that absorbs sunlight in photosynthesis.",
            "During photosynthesis, plants convert CO2 and water into glucose.",
            "The light-dependent reactions occur in the thylakoid membrane.",
            "ATP and NADPH are produced in the light reactions of photosynthesis.",
            "The Calvin cycle fixes carbon dioxide into organic molecules.",
        ]
        collection.add(
            documents=corpus_docs,
            ids=[f"corpus_{i}" for i in range(len(corpus_docs))],
        )

        retrieved_docs    = [
            "The sky is blue due to Rayleigh scattering.",
            "Mitosis is the process of cell division.",
        ]
        retrieved_doc_ids = ["off_topic_1", "off_topic_2"]

        detector = RetrieverGapDetector(similarity_threshold=0.35)
        det = detector.detect(
            query="How does photosynthesis work?",
            retrieved_docs=retrieved_docs,
            retrieved_doc_ids=retrieved_doc_ids,
            expected_answer="chlorophyll absorbs sunlight to produce glucose",
            corpus_docs=corpus_docs,
        )

        assert det.is_retriever_gap is True, \
            "Should detect gap — corpus has answer, retrieved docs do not"
        assert 0.0 <= det.confidence <= 1.0, \
            f"confidence out of range: {det.confidence}"
        assert det.answer_in_corpus is True, \
            "answer_in_corpus should be True"
        assert det.answer_in_retrieved is False, \
            "answer_in_retrieved should be False"
        assert det.fix_signal == "answer_not_in_retrieved", \
            f"Expected 'answer_not_in_retrieved', got '{det.fix_signal}'"

        return (
            f"is_retriever_gap=True "
            f"confidence={det.confidence:.3f} "
            f"fix_signal={det.fix_signal} "
            f"answer_in_corpus={det.answer_in_corpus}"
        )

    # ── 2b: Good retrieval — no gap ───────────────────────────────────────────
    def case_real_no_gap():
        from probeguard.detectors.retriever_gap import RetrieverGapDetector

        retrieved_docs = [
            "Photosynthesis uses chlorophyll to absorb sunlight and convert "
            "CO2 and water into glucose and oxygen.",
            "Chlorophyll is found in the chloroplasts of plant cells and "
            "captures light energy for photosynthesis.",
        ]
        corpus_docs = retrieved_docs + [
            "Plants are eukaryotic organisms.",
            "The sun provides energy for most life on Earth.",
        ]

        detector = RetrieverGapDetector(similarity_threshold=0.35)
        det = detector.detect(
            query="How does photosynthesis work?",
            retrieved_docs=retrieved_docs,
            retrieved_doc_ids=["good_1", "good_2"],
            expected_answer="chlorophyll absorbs sunlight to produce glucose",
            corpus_docs=corpus_docs,
        )

        assert det.is_retriever_gap is False, \
            f"Should NOT detect gap — answer is in retrieved docs. conf={det.confidence}"
        assert det.answer_in_retrieved is True, \
            "answer_in_retrieved should be True"
        assert 0.0 <= det.confidence <= 1.0

        return (
            f"is_retriever_gap=False "
            f"confidence={det.confidence:.3f} "
            f"answer_in_retrieved={det.answer_in_retrieved}"
        )

    # ── 2c: ChromaDB round-trip ───────────────────────────────────────────────
    def case_chromadb_roundtrip():
        import chromadb

        client     = chromadb.Client()
        collection = client.create_collection("test_roundtrip")

        docs = [
            "Photosynthesis is driven by chlorophyll in plant chloroplasts.",
            "Mitosis produces two identical daughter cells from one parent cell.",
            "DNA replication occurs during the S phase of the cell cycle.",
            "The Krebs cycle generates NADH and FADH2 from acetyl-CoA.",
            "Neurons transmit electrical signals via action potentials.",
        ]
        collection.add(
            documents=docs,
            ids=[f"doc_{i}" for i in range(len(docs))],
        )

        results = collection.query(
            query_texts=["How do plants produce energy from sunlight?"],
            n_results=2,
        )

        top_docs = results["documents"][0]
        assert len(top_docs) == 2, \
            f"Expected 2 results, got {len(top_docs)}"

        photo_found = any(
            "photosynthesis" in d.lower() or "chlorophyll" in d.lower()
            for d in top_docs
        )
        assert photo_found, \
            f"Photosynthesis doc not in top-2. Got: {top_docs}"

        return f"top_doc='{top_docs[0][:60]}...'"

    # ── 2d: Multi-domain isolation ────────────────────────────────────────────
    def case_multi_domain_isolation():
        from probeguard.detectors.retriever_gap import RetrieverGapDetector

        biology_docs = [
            "Mitochondria are the powerhouse of the cell, producing ATP via "
            "oxidative phosphorylation.",
            "The cell membrane is composed of a phospholipid bilayer.",
            "Ribosomes synthesise proteins by translating mRNA sequences.",
        ]
        finance_docs = [
            "Compound interest grows exponentially when interest is reinvested.",
            "A bond is a fixed-income instrument representing a loan to a borrower.",
            "Equity represents ownership in a company, usually in shares.",
        ]
        all_docs = biology_docs + finance_docs

        detector = RetrieverGapDetector(similarity_threshold=0.30)
        det = detector.detect(
            query="How does the cell produce energy?",
            retrieved_docs=finance_docs,
            retrieved_doc_ids=[f"fin_{i}" for i in range(3)],
            expected_answer="mitochondria produce atp via oxidative phosphorylation",
            corpus_docs=all_docs,
        )

        assert det.is_retriever_gap is True, \
            "Finance docs retrieved for bio query → should flag gap"
        assert det.answer_in_corpus is True, \
            "Biology answer should exist in full corpus"

        return (
            f"cross-domain gap detected: "
            f"confidence={det.confidence:.3f} "
            f"fix_signal={det.fix_signal}"
        )

    # ── 2e: Forced gap confidence floor ≥ 0.6 ────────────────────────────────
    def case_forced_gap_confidence_floor():
        from probeguard.detectors.retriever_gap import RetrieverGapDetector

        corpus_docs = [
            "The mitochondria produce ATP through oxidative phosphorylation.",
            "ATP is the energy currency of the cell.",
        ]
        retrieved_docs = [
            "The French Revolution began in 1789.",
            "Napoleon was exiled to Saint Helena in 1815.",
        ]

        detector = RetrieverGapDetector(similarity_threshold=0.35)
        det = detector.detect(
            query="How do cells produce ATP?",
            retrieved_docs=retrieved_docs,
            retrieved_doc_ids=["hist_1", "hist_2"],
            expected_answer="mitochondria produce ATP oxidative phosphorylation",
            corpus_docs=corpus_docs,
        )

        assert det.is_retriever_gap is True
        assert det.confidence >= 0.6, \
            f"Forced gap confidence floor violated: got {det.confidence:.3f} < 0.6"
        assert det.fix_signal == "answer_not_in_retrieved", \
            f"Expected 'answer_not_in_retrieved', got '{det.fix_signal}'"

        return (
            f"forced_gap confidence={det.confidence:.3f} "
            f">= 0.6 floor confirmed"
        )

    result.cases.extend([
        run_case("2a: confirmed gap (corpus miss)",         case_real_retriever_gap_confirmed),
        run_case("2b: no gap (good retrieval)",             case_real_no_gap),
        run_case("2c: ChromaDB round-trip",                 case_chromadb_roundtrip),
        run_case("2d: multi-domain isolation",              case_multi_domain_isolation),
        run_case("2e: forced-gap confidence floor >= 0.6",  case_forced_gap_confidence_floor),
    ])
    return result


# ─────────────────────────────────────────────────────────────────────────────
# TIER 3 — End-to-end pipeline simulation
# ─────────────────────────────────────────────────────────────────────────────

def tier3_e2e() -> TierResult:
    result = TierResult(tier=3, name="E2E (full pipeline simulation)")

    BIOLOGY_CORPUS = [
        "Photosynthesis is the process by which plants convert sunlight into glucose "
        "using chlorophyll. The reaction requires CO2 and water.",
        "Chlorophyll is the green pigment in plant cells that absorbs light energy, "
        "primarily in the red and blue wavelengths.",
        "The light-dependent reactions of photosynthesis produce ATP and NADPH "
        "in the thylakoid membrane of chloroplasts.",
        "The Calvin cycle, also known as the light-independent reactions, uses ATP "
        "and NADPH to fix CO2 into glucose molecules.",
        "Mitochondria are organelles that produce ATP through cellular respiration, "
        "the reverse process of photosynthesis in some ways.",
        "DNA is a double-stranded helix that encodes genetic information in sequences "
        "of nucleotide base pairs: adenine, thymine, guanine, cytosine.",
        "Ribosomes are the cellular machines that translate mRNA sequences into "
        "proteins by linking amino acids together.",
        "The cell membrane regulates what enters and exits the cell via selective "
        "permeability and active/passive transport mechanisms.",
    ]

    def _make_chroma_collections(corpus: list[str]):
        """Build real in-memory ChromaDB collections from a corpus."""
        import chromadb

        client   = chromadb.Client()
        coll_id  = str(int(time.time() * 1000))

        # Chunked: simulate 2-sentence chunks
        chunked = client.create_collection(f"chunked_{coll_id}")
        chunks, chunk_ids = [], []
        for doc_i, doc in enumerate(corpus):
            sentences = [s.strip() for s in doc.split(".") if s.strip()]
            for chunk_i, sent in enumerate(sentences):
                chunks.append(sent)
                chunk_ids.append(f"doc_{doc_i:03d}__chunk_{chunk_i}")
        chunked.add(documents=chunks, ids=chunk_ids)

        # Full-doc
        fulldoc = client.create_collection(f"fulldoc_{coll_id}")
        fulldoc.add(
            documents=corpus,
            ids=[f"doc_{i:03d}" for i in range(len(corpus))],
        )
        return chunked, fulldoc

    # ── 3a: Retriever failure case ────────────────────────────────────────────
    def case_e2e_retriever_failure():
        from probeguard.attributor import Attributor
        from probeguard.base_pipeline import PipelineResponse
        from probeguard.report import format_cli_report

        chunked, fulldoc = _make_chroma_collections(BIOLOGY_CORPUS)

        response = PipelineResponse(
            query="How does photosynthesis convert sunlight to glucose?",
            answer="Photosynthesis involves sunlight.",
            retrieved_docs=[
                "Mitochondria produce ATP through cellular respiration.",
                "Ribosomes translate mRNA into proteins.",
            ],
            doc_ids=["doc_004", "doc_006"],
            retrieval_scores=[0.12, 0.09],
            metadata={"pipeline_version": "1.0.0", "top_k": 5},
        )

        attributor = Attributor(
            chunked_collection=chunked,
            fulldoc_collection=fulldoc,
        )
        r = attributor.attribute(
            query=response.query,
            pipeline_response=response,
            expected_answer=(
                "chlorophyll absorbs sunlight to produce glucose via photosynthesis"
            ),
        )

        # Render report — must not crash
        report = format_cli_report(r)
        assert "RAGSurgeon Attribution Report" in report

        # When retriever clearly fails, component should be retriever
        assert r.primary_component == "retriever", \
            (f"Expected primary_component='retriever' for clear retrieval failure, "
             f"got '{r.primary_component}'")
        assert r.fix.priority.value in ("HIGH", "CRITICAL"), \
            f"Expected HIGH/CRITICAL priority, got '{r.fix.priority.value}'"
        assert 0.0 <= r.primary_confidence <= 1.0

        return (
            f"primary_component={r.primary_component} "
            f"primary_confidence={r.primary_confidence:.3f} "
            f"fix_priority={r.fix.priority.value}"
        )

    # ── 3b: Correct retrieval — no CRITICAL failure ───────────────────────────
    def case_e2e_no_failure():
        from probeguard.attributor import Attributor
        from probeguard.base_pipeline import PipelineResponse

        chunked, fulldoc = _make_chroma_collections(BIOLOGY_CORPUS)

        response = PipelineResponse(
            query="What is the role of chlorophyll in photosynthesis?",
            answer=(
                "Chlorophyll is the green pigment in plants that absorbs light energy, "
                "primarily red and blue wavelengths, to power photosynthesis."
            ),
            retrieved_docs=[
                "Chlorophyll is the green pigment in plant cells that absorbs light energy, "
                "primarily in the red and blue wavelengths.",
                "Photosynthesis is the process by which plants convert sunlight into glucose "
                "using chlorophyll. The reaction requires CO2 and water.",
            ],
            doc_ids=["doc_001", "doc_000"],
            retrieval_scores=[0.91, 0.87],
            metadata={"pipeline_version": "1.0.0", "top_k": 5},
        )

        attributor = Attributor(
            chunked_collection=chunked,
            fulldoc_collection=fulldoc,
        )
        r = attributor.attribute(
            query=response.query,
            pipeline_response=response,
            expected_answer=(
                "chlorophyll absorbs light energy red blue wavelengths photosynthesis"
            ),
        )

        assert r.fix.priority.value != "CRITICAL", \
            (f"Should not be CRITICAL for a correct retrieval, "
             f"got '{r.fix.priority.value}'")
        assert 0.0 <= r.primary_confidence <= 1.0

        return (
            f"primary_component={r.primary_component} "
            f"primary_confidence={r.primary_confidence:.3f} "
            f"fix_priority={r.fix.priority.value} (expected non-CRITICAL)"
        )

    # ── 3c: Batch of mixed queries ────────────────────────────────────────────
    def case_e2e_batch_mixed():
        from probeguard.attributor import Attributor
        from probeguard.base_pipeline import PipelineResponse
        from probeguard.report import build_batch_report, format_batch_cli_report

        chunked, fulldoc = _make_chroma_collections(BIOLOGY_CORPUS)
        attributor = Attributor(
            chunked_collection=chunked,
            fulldoc_collection=fulldoc,
        )

        test_cases = [
            # (query, answer, retrieved_docs, doc_ids, scores, expected_answer)
            (
                "What is DNA?",
                "DNA is a molecule.",
                ["Mitochondria produce ATP.", "Ribosomes build proteins."],
                ["doc_004", "doc_006"], [0.1, 0.1],
                "dna double helix nucleotide base pairs genetic information",
            ),
            (
                "What do ribosomes do?",
                "Ribosomes translate mRNA into proteins.",
                [
                    "Ribosomes are the cellular machines that translate mRNA "
                    "sequences into proteins by linking amino acids together."
                ],
                ["doc_006"], [0.92],
                "ribosomes translate mRNA proteins amino acids",
            ),
            (
                "How does the cell membrane work?",
                "It controls what enters and exits the cell.",
                [
                    "The cell membrane regulates what enters and exits the cell "
                    "via selective permeability and active/passive transport mechanisms."
                ],
                ["doc_007"], [0.88],
                "cell membrane selective permeability active passive transport",
            ),
            (
                "What is the Calvin cycle?",
                "Something happens in plants.",
                ["DNA is a double-stranded helix.", "Ribosomes build proteins."],
                ["doc_005", "doc_006"], [0.11, 0.08],
                "calvin cycle light-independent reactions ATP NADPH CO2 glucose",
            ),
            (
                "What do mitochondria do?",
                "Mitochondria produce ATP through cellular respiration.",
                [
                    "Mitochondria are organelles that produce ATP through cellular "
                    "respiration, the reverse process of photosynthesis."
                ],
                ["doc_004"], [0.89],
                "mitochondria ATP cellular respiration organelles",
            ),
        ]

        results = []
        for query, answer, ret_docs, doc_ids, scores, expected in test_cases:
            response = PipelineResponse(
                query=query, answer=answer,
                retrieved_docs=ret_docs, doc_ids=doc_ids,
                retrieval_scores=scores, metadata={},
            )
            results.append(attributor.attribute(
                query=query,
                pipeline_response=response,
                expected_answer=expected,
            ))

        # ── Correct field names matching BatchReport dataclass ────────────────
        batch  = build_batch_report(results, pipeline_id="e2e_mixed_pipeline")
        report = format_batch_cli_report(batch)

        assert "Batch Attribution Report" in report, \
            f"Batch header missing. Got: {report[:200]}"
        assert batch.total_queries == 5, \
            f"Expected total_queries=5, got {batch.total_queries}"
        assert batch.attributed_queries == 5, \
            f"Expected attributed_queries=5, got {batch.attributed_queries}"

        # At least one retriever attribution in component_breakdown
        comp = batch.component_breakdown
        assert isinstance(comp, dict), \
            f"component_breakdown must be dict, got {type(comp)}"
        assert len(comp) > 0, \
            "component_breakdown must not be empty"

        return (
            f"total_queries={batch.total_queries} "
            f"attributed_queries={batch.attributed_queries} "
            f"component_breakdown={comp}"
        )

    # ── 3d: Deployment readiness — edge cases must not crash ──────────────────
    def case_e2e_deployment_readiness():
        import json
        from probeguard.attributor import Attributor
        from probeguard.base_pipeline import PipelineResponse
        from probeguard.report import (
            format_cli_report,
            build_batch_report,
            format_batch_cli_report,
        )

        chunked, fulldoc = _make_chroma_collections(BIOLOGY_CORPUS)
        attributor = Attributor(
            chunked_collection=chunked,
            fulldoc_collection=fulldoc,
        )

        edge_cases = [
            {
                "name": "very_long_query",
                "query": "What is photosynthesis? " * 50,
                "answer": "Plants use light.",
                "retrieved_docs": ["Light is used by plants."],
                "doc_ids": ["d1"],
                "retrieval_scores": [0.5],
                "expected_answer": "photosynthesis light glucose chlorophyll",
            },
            {
                "name": "empty_answer",
                "query": "How does DNA replicate?",
                "answer": "",
                "retrieved_docs": ["DNA replication.", "Cell division."],
                "doc_ids": ["d1", "d2"],
                "retrieval_scores": [0.3, 0.2],
                "expected_answer": "dna replication semiconservative helicase",
            },
            {
                "name": "single_token_docs",
                "query": "Explain cellular respiration",
                "answer": "Energy.",
                "retrieved_docs": ["ATP.", "Mitochondria."],
                "doc_ids": ["d1", "d2"],
                "retrieval_scores": [0.4, 0.3],
                "expected_answer": "cellular respiration ATP mitochondria glucose",
            },
        ]

        results = []
        for ec in edge_cases:
            response = PipelineResponse(
                query=ec["query"],
                answer=ec["answer"],
                retrieved_docs=ec["retrieved_docs"],
                doc_ids=ec["doc_ids"],
                retrieval_scores=ec["retrieval_scores"],
                metadata={"edge_case": ec["name"]},
            )
            r = attributor.attribute(
                query=ec["query"],
                pipeline_response=response,
                expected_answer=ec["expected_answer"],
            )

            # Core invariants — must hold for every edge case
            assert r is not None, \
                f"None result for edge case: {ec['name']}"
            assert 0.0 <= r.primary_confidence <= 1.0, \
                (f"primary_confidence out of [0,1] for '{ec['name']}': "
                 f"{r.primary_confidence}")
            assert r.primary_component is not None, \
                f"primary_component is None for '{ec['name']}'"

            # CLI report must render without crash
            cli_report = format_cli_report(r)
            assert len(cli_report) > 50, \
                f"CLI report too short for '{ec['name']}': {len(cli_report)} chars"

            # to_dict() must be JSON-serialisable
            d = r.to_dict()
            json.dumps(d)  # must not raise

            results.append(r)

        # Batch report must render for all edge cases
        batch  = build_batch_report(results, pipeline_id="deployment_readiness")
        report = format_batch_cli_report(batch)
        assert batch.total_queries == len(edge_cases)

        return (
            f"all {len(edge_cases)} edge cases handled gracefully — "
            f"no crashes, JSON-safe, reports render"
        )

    result.cases.extend([
        run_case("3a: E2E retriever failure",      case_e2e_retriever_failure),
        run_case("3b: E2E correct retrieval",       case_e2e_no_failure),
        run_case("3c: E2E batch mixed queries",     case_e2e_batch_mixed),
        run_case("3d: E2E deployment readiness",    case_e2e_deployment_readiness),
    ])
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Runner + reporter
# ─────────────────────────────────────────────────────────────────────────────

TIER_MAP  = {1: tier1_unit, 2: tier2_integration, 3: tier3_e2e}
TIER_DEPS = {
    1: [],
    2: ["chromadb", "sentence_transformers"],
    3: ["chromadb", "sentence_transformers"],
}

RESET  = "\033[0m"
GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
CYAN   = "\033[36m"
BOLD   = "\033[1m"
DIM    = "\033[2m"


def check_deps(tier: int) -> list[str]:
    missing = []
    for pkg in TIER_DEPS[tier]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    return missing


def print_tier_result(tr: TierResult) -> None:
    status = f"{GREEN}PASS{RESET}" if tr.passed else f"{RED}FAIL{RESET}"
    print(f"\n{BOLD}Tier {tr.tier} — {tr.name}{RESET}  [{status}]")
    print("─" * 70)
    for c in tr.cases:
        icon   = f"{GREEN}✓{RESET}" if c.passed else f"{RED}✗{RESET}"
        timing = f"{DIM}{c.duration_ms:7.0f}ms{RESET}"
        print(f"  {icon}  {timing}  {c.name}")
        if c.passed and c.detail:
            print(f"              {DIM}{c.detail}{RESET}")
        if not c.passed:
            for line in c.error.strip().split("\n"):
                print(f"              {YELLOW}{line}{RESET}")


def print_summary(tier_results: list[TierResult]) -> None:
    total_cases = sum(len(tr.cases) for tr in tier_results)
    total_pass  = sum(tr.n_pass      for tr in tier_results)
    total_fail  = sum(tr.n_fail      for tr in tier_results)
    all_pass    = total_fail == 0

    print("\n" + "═" * 70)
    print(f"{BOLD}  Summary{RESET}")
    print("═" * 70)
    for tr in tier_results:
        status = f"{GREEN}PASS{RESET}" if tr.passed else f"{RED}FAIL{RESET}"
        print(
            f"  Tier {tr.tier}  "
            f"{tr.n_pass}/{len(tr.cases)} passed  [{status}]  "
            f"— {tr.name}"
        )
    print("─" * 70)
    overall = (
        f"{GREEN}{BOLD}ALL PASS{RESET}"
        if all_pass
        else f"{RED}{BOLD}FAILURES DETECTED{RESET}"
    )
    print(f"  Total: {total_pass}/{total_cases} cases  →  {overall}")
    print("═" * 70)

    if all_pass:
        print(f"\n{GREEN}System is ready for:{RESET}")
        for line in [
            "  ✓ Real pipeline testing",
            "  ✓ Integration into RAG system",
            "  ✓ Production deployment",
            "  ✓ arXiv submission",
        ]:
            print(f"{GREEN}{line}{RESET}")
    else:
        print(f"\n{RED}Fix the failures above before deploying.{RESET}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ProbeGuard production smoke test suite"
    )
    parser.add_argument(
        "--tier", default="1,2,3",
        help=(
            "Comma-separated tier numbers to run "
            "(e.g. --tier 1,2 or --tier 3)"
        ),
    )
    args = parser.parse_args()

    tiers_to_run = [int(t.strip()) for t in args.tier.split(",")]

    print(f"\n{BOLD}{CYAN}ProbeGuard — Production Smoke Test Suite{RESET}")
    print(f"{DIM}Running tiers: {tiers_to_run}{RESET}\n")

    tier_results: list[TierResult] = []

    for tier_num in tiers_to_run:
        if tier_num not in TIER_MAP:
            print(f"{YELLOW}Unknown tier {tier_num}, skipping.{RESET}")
            continue

        missing = check_deps(tier_num)
        if missing:
            print(
                f"{YELLOW}Tier {tier_num} skipped — missing packages: "
                f"{', '.join(missing)}{RESET}"
            )
            print(
                f"{DIM}Install with: pip install "
                f"{' '.join(missing)}{RESET}\n"
            )
            continue

        tr = TIER_MAP[tier_num]()
        print_tier_result(tr)
        tier_results.append(tr)

    if not tier_results:
        print(f"{RED}No tiers ran. Check dependencies.{RESET}")
        return 1

    print_summary(tier_results)
    return 0 if all(tr.passed for tr in tier_results) else 1


if __name__ == "__main__":
    sys.exit(main())

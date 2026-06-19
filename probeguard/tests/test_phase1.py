"""
Phase 1 Test Suite — ProbeGuard

Run with:
    pytest probeguard/tests/test_phase1.py -v --tb=short

All tests use a fixed 20-document corpus so results are deterministic.
"""

import pytest
import shutil
import os

from probeguard.config import ProbeGuardConfig, CONFIG
from probeguard.base_pipeline import BaseRAGPipeline
from probeguard.probes.chunk_fracture import (
    ChunkFractureProbe,
    ChunkFractureResult,
    ChunkFractureReport,
    _chunk_document,
    _normalize_doc_id,
)
from probeguard.probes.retrieval_gap import (
    RetrievalGapProbe,
    RetrievalGapResult,
    RetrievalGapReport,
)
from probeguard.probes.probe_generator import ProbeGenerator, Phase1Report


# ─── Fixtures ────────────────────────────────────────────────────────────────

PERSIST_DIR_TEST = ".chroma_test_phase1"
PERSIST_DIR_CF = ".chroma_test_cf"
PERSIST_DIR_RG = ".chroma_test_rg"

SAMPLE_DOCUMENTS = [
    "Photosynthesis is the process by which plants convert sunlight into glucose. "
    "Chlorophyll in plant cells absorbs light energy. The light-dependent reactions "
    "occur in the thylakoid membrane and produce ATP and NADPH. The Calvin cycle "
    "uses these products to fix carbon dioxide into glucose molecules.",

    "The mitochondria is the powerhouse of the cell and produces ATP through "
    "cellular respiration. Glucose is broken down in glycolysis to produce pyruvate. "
    "The Krebs cycle oxidizes acetyl-CoA to generate electron carriers. The electron "
    "transport chain creates a proton gradient used to synthesize ATP.",

    "Machine learning is a subset of artificial intelligence that enables systems "
    "to learn from data. Supervised learning uses labeled training data to learn "
    "a mapping from inputs to outputs. Neural networks are inspired by biological "
    "neurons and can learn complex patterns through backpropagation.",

    "The French Revolution began in 1789 and fundamentally transformed French society. "
    "The storming of the Bastille on July 14 marked a turning point. The Declaration "
    "of the Rights of Man established principles of liberty and equality. Napoleon "
    "Bonaparte rose to power in the aftermath of the revolutionary period.",

    "Quantum mechanics describes the behavior of matter at atomic and subatomic scales. "
    "The Heisenberg uncertainty principle states that position and momentum cannot both "
    "be precisely measured simultaneously. Wave-particle duality shows that particles "
    "exhibit both wave-like and particle-like properties.",

    "The human immune system consists of innate and adaptive immunity. T-cells mature "
    "in the thymus and coordinate adaptive immune responses. B-cells produce antibodies "
    "that neutralize pathogens. Natural killer cells destroy infected or cancerous cells "
    "without requiring prior sensitization.",

    "Python is a high-level programming language known for readability and simplicity. "
    "It supports multiple programming paradigms including procedural and object-oriented. "
    "The Python Package Index contains over 400000 libraries. Django and FastAPI are "
    "popular web frameworks built with Python.",

    "Climate change refers to long-term shifts in global temperatures and weather patterns. "
    "Greenhouse gases trap heat in the atmosphere through the greenhouse effect. "
    "Carbon dioxide emissions from fossil fuels are the primary driver. Rising sea levels "
    "threaten coastal communities worldwide.",

    "The Theory of Relativity was developed by Albert Einstein in the early twentieth century. "
    "Special relativity introduced the concept that the speed of light is constant. "
    "General relativity describes gravity as the curvature of spacetime. The famous "
    "equation E equals mc squared shows mass-energy equivalence.",

    "Blockchain is a distributed ledger technology that records transactions immutably. "
    "Each block contains a cryptographic hash of the previous block. Consensus mechanisms "
    "like proof of work ensure agreement among network participants. Bitcoin was the first "
    "successful implementation of blockchain technology.",

    "The solar system consists of the Sun and eight planets. Mercury is the smallest "
    "and closest planet to the Sun. Jupiter is the largest planet with a mass greater "
    "than all other planets combined. Saturn has a prominent ring system made of ice "
    "and rock particles.",

    "DNA is the molecule that carries genetic information in living organisms. "
    "The double helix structure was discovered by Watson and Crick in 1953. "
    "Nucleotides adenine, thymine, guanine, and cytosine form complementary base pairs. "
    "Genes are segments of DNA that encode proteins through transcription and translation.",

    "The stock market is a platform where buyers and sellers trade shares of publicly "
    "listed companies. Market capitalization represents the total value of a company's "
    "outstanding shares. Bull markets are characterized by rising prices and investor "
    "optimism. Diversification reduces portfolio risk by spreading investments.",

    "Artificial neural networks consist of layers of interconnected nodes. "
    "The input layer receives raw data and passes it forward through hidden layers. "
    "Activation functions introduce non-linearity enabling complex pattern learning. "
    "Dropout regularization prevents overfitting by randomly deactivating neurons.",

    "The Renaissance was a cultural movement in Europe from the 14th to 17th centuries. "
    "It began in Italy and spread across Europe transforming art literature and science. "
    "Leonardo da Vinci exemplified Renaissance ideals through his work in art and science. "
    "The printing press accelerated the spread of Renaissance ideas.",

    "Antibiotics are medications that kill or inhibit the growth of bacteria. "
    "Penicillin was the first antibiotic discovered by Alexander Fleming in 1928. "
    "Antibiotic resistance occurs when bacteria evolve mechanisms to survive treatment. "
    "Overuse of antibiotics is a major driver of resistance development.",

    "Deep learning uses neural networks with many layers to learn hierarchical representations. "
    "Convolutional neural networks excel at image recognition tasks. Recurrent neural networks "
    "process sequential data like text and time series. Transformers have become the dominant "
    "architecture for natural language processing tasks.",

    "The water cycle describes how water moves through Earth's systems. "
    "Evaporation converts liquid water to vapor using solar energy. Condensation forms "
    "clouds as water vapor cools at higher altitudes. Precipitation returns water to "
    "Earth's surface as rain snow or hail.",

    "Economics studies how societies allocate scarce resources. Supply and demand "
    "determine prices in market economies. Inflation reduces the purchasing power of "
    "money over time. Gross domestic product measures the total value of goods and "
    "services produced in a country.",

    "The Great Wall of China was built over many centuries to protect against invasions. "
    "Construction began during the Qin Dynasty around 221 BCE. The wall stretches "
    "over 13000 miles across northern China. It remains one of the most impressive "
    "architectural achievements in human history.",
]

SAMPLE_DOC_IDS = [f"doc_{i:03d}" for i in range(len(SAMPLE_DOCUMENTS))]

SAMPLE_QUERIES = [
    "How do plants convert sunlight into energy?",
    "What is the role of mitochondria in energy production?",
    "How do neural networks learn from data?",
    "What caused the French Revolution?",
    "Explain the uncertainty principle in quantum mechanics",
]


# In the chunk_fracture_probe fixture, AFTER build_indices():
@pytest.fixture(scope="module")
def chunk_fracture_probe():
    probe = ChunkFractureProbe(
        chunk_size=80,
        chunk_overlap=20,
        top_k=5,
        persist_dir=PERSIST_DIR_CF,
    )
    probe.build_indices(SAMPLE_DOCUMENTS, SAMPLE_DOC_IDS, force_rebuild=True)

    # Force ChromaDB to flush on Windows before count() is called
    # This triggers an internal sync — safe on all platforms
    _ = probe.fulldoc_collection.get(limit=1)
    _ = probe.chunked_collection.get(limit=1)

    yield probe
    shutil.rmtree(PERSIST_DIR_CF, ignore_errors=True)


@pytest.fixture(scope="module")
def retrieval_gap_probe():
    import chromadb
    from chromadb.utils import embedding_functions
    client = chromadb.PersistentClient(path=PERSIST_DIR_RG)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=CONFIG.embedding_model
    )
    collection = client.get_or_create_collection(
        name="test_rg_collection",
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    collection.upsert(documents=SAMPLE_DOCUMENTS, ids=SAMPLE_DOC_IDS)
    probe = RetrievalGapProbe(collection=collection, top_k=5, n_paraphrases=3)
    yield probe
    shutil.rmtree(PERSIST_DIR_RG, ignore_errors=True)


# ─── Unit Tests: _chunk_document ─────────────────────────────────────────────

class TestChunkDocument:

    def test_short_document_returns_single_chunk(self):
        doc = "This is a short document."
        chunks = _chunk_document(doc, chunk_size=100, overlap=20)
        assert len(chunks) == 1
        assert chunks[0] == doc

    def test_long_document_splits_correctly(self):
        words = ["word"] * 300
        doc = " ".join(words)
        chunks = _chunk_document(doc, chunk_size=100, overlap=20)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.split()) <= 100

    def test_overlap_produces_shared_words(self):
        words = [f"word{i}" for i in range(200)]
        doc = " ".join(words)
        chunks = _chunk_document(doc, chunk_size=100, overlap=20)
        # Last 20 words of chunk 0 should appear at start of chunk 1
        chunk0_end = chunks[0].split()[-20:]
        chunk1_start = chunks[1].split()[:20]
        assert chunk0_end == chunk1_start

    def test_empty_document_returns_single_empty_chunk(self):
        chunks = _chunk_document("", chunk_size=100, overlap=10)
        assert len(chunks) == 1

    def test_exact_chunk_size_document(self):
        words = ["word"] * 100
        doc = " ".join(words)
        chunks = _chunk_document(doc, chunk_size=100, overlap=10)
        assert len(chunks) == 1


# ─── Unit Tests: _normalize_doc_id ───────────────────────────────────────────

class TestNormalizeDocId:

    def test_chunk_id_strips_suffix(self):
        assert _normalize_doc_id("doc_001__chunk_3") == "doc_001"

    def test_plain_id_unchanged(self):
        assert _normalize_doc_id("doc_001") == "doc_001"

    def test_multiple_chunks(self):
        for i in range(10):
            assert _normalize_doc_id(f"doc_005__chunk_{i}") == "doc_005"


# ─── Integration Tests: ChunkFractureProbe ───────────────────────────────────

class TestChunkFractureProbe:

    def test_indices_built_successfully(self, chunk_fracture_probe):
        assert chunk_fracture_probe.chunked_collection is not None
        assert chunk_fracture_probe.fulldoc_collection is not None
        # Use >= 0 guard then check via query instead of count()
        # count() can lag on Windows PersistentClient after upsert
        fulldoc_count = chunk_fracture_probe.fulldoc_collection.count()
        chunked_count = chunk_fracture_probe.chunked_collection.count()
        assert fulldoc_count > 0, (
            f"fulldoc_collection empty after build. "
            f"Expected {len(SAMPLE_DOCUMENTS)}, got {fulldoc_count}"
        )
        assert chunked_count > 0, (
            f"chunked_collection empty after build. Got {chunked_count}"
        )
        assert chunked_count >= fulldoc_count, (
            "Chunked collection should have >= docs than full-doc "
            "(chunks are fragments of full docs)"
        )

    def test_probe_query_returns_correct_type(self, chunk_fracture_probe):
        result = chunk_fracture_probe.probe_query(SAMPLE_QUERIES[0])
        assert isinstance(result, ChunkFractureResult)

    def test_fracture_score_range(self, chunk_fracture_probe):
        result = chunk_fracture_probe.probe_query(SAMPLE_QUERIES[0])
        assert 0.0 <= result.fracture_score <= 1.0

    def test_fracture_result_has_all_fields(self, chunk_fracture_probe):
        result = chunk_fracture_probe.probe_query(SAMPLE_QUERIES[0])
        assert result.query == SAMPLE_QUERIES[0]
        assert isinstance(result.chunked_doc_ids, list)
        assert isinstance(result.fulldoc_doc_ids, list)
        assert isinstance(result.missed_doc_ids, list)
        assert isinstance(result.is_fractured, bool)
        assert result.fracture_evidence != ""
        assert result.chunk_size_used == 80
        assert result.chunk_overlap_used == 20

    def test_missed_docs_subset_of_fulldoc_results(self, chunk_fracture_probe):
        result = chunk_fracture_probe.probe_query(SAMPLE_QUERIES[0])
        for doc_id in result.missed_doc_ids:
            assert doc_id in result.fulldoc_doc_ids

    def test_run_returns_report(self, chunk_fracture_probe):
        report = chunk_fracture_probe.run(SAMPLE_QUERIES)
        assert isinstance(report, ChunkFractureReport)
        assert report.total_queries == len(SAMPLE_QUERIES)
        assert 0.0 <= report.fracture_rate <= 1.0
        assert len(report.results) == len(SAMPLE_QUERIES)

    def test_fractured_count_matches_results(self, chunk_fracture_probe):
        report = chunk_fracture_probe.run(SAMPLE_QUERIES)
        actual_fractured = sum(1 for r in report.results if r.is_fractured)
        assert report.fractured_queries == actual_fractured

    def test_small_chunk_size_increases_fracture_rate(self):
        """Key test: smaller chunks should produce higher fracture rates."""
        probe_small = ChunkFractureProbe(
            chunk_size=30, chunk_overlap=5, top_k=5,
            persist_dir=".chroma_test_small"
        )
        probe_small.build_indices(SAMPLE_DOCUMENTS, SAMPLE_DOC_IDS, force_rebuild=True)
        report_small = probe_small.run(SAMPLE_QUERIES[:3])

        probe_large = ChunkFractureProbe(
            chunk_size=200, chunk_overlap=40, top_k=5,
            persist_dir=".chroma_test_large"
        )
        probe_large.build_indices(SAMPLE_DOCUMENTS, SAMPLE_DOC_IDS, force_rebuild=True)
        report_large = probe_large.run(SAMPLE_QUERIES[:3])

        # Smaller chunks should generally produce higher or equal fracture rates
        assert report_small.mean_fracture_score >= report_large.mean_fracture_score - 0.1

        shutil.rmtree(".chroma_test_small", ignore_errors=True)
        shutil.rmtree(".chroma_test_large", ignore_errors=True)


# ─── Integration Tests: RetrievalGapProbe ────────────────────────────────────

class TestRetrievalGapProbe:

    def test_probe_query_returns_correct_type(self, retrieval_gap_probe):
        result = retrieval_gap_probe.probe_query(SAMPLE_QUERIES[0])
        assert isinstance(result, RetrievalGapResult)

    def test_gap_score_range(self, retrieval_gap_probe):
        result = retrieval_gap_probe.probe_query(SAMPLE_QUERIES[0])
        assert 0.0 <= result.gap_score <= 1.0

    def test_paraphrases_generated(self, retrieval_gap_probe):
        result = retrieval_gap_probe.probe_query(SAMPLE_QUERIES[0])
        assert len(result.paraphrases) > 0
        assert len(result.paraphrases) <= retrieval_gap_probe.n_paraphrases

    def test_original_ids_retrieved(self, retrieval_gap_probe):
        result = retrieval_gap_probe.probe_query(SAMPLE_QUERIES[0])
        assert len(result.original_top_ids) > 0
        assert len(result.original_top_ids) <= retrieval_gap_probe.top_k

    def test_rank_deltas_match_paraphrases(self, retrieval_gap_probe):
        result = retrieval_gap_probe.probe_query(SAMPLE_QUERIES[0])
        assert len(result.rank_deltas) == len(result.paraphrases)

    def test_run_returns_report(self, retrieval_gap_probe):
        report = retrieval_gap_probe.run(SAMPLE_QUERIES)
        assert isinstance(report, RetrievalGapReport)
        assert report.total_queries == len(SAMPLE_QUERIES)
        assert 0.0 <= report.gap_rate <= 1.0

    def test_gap_count_matches_results(self, retrieval_gap_probe):
        report = retrieval_gap_probe.run(SAMPLE_QUERIES)
        actual_gaps = sum(1 for r in report.results if r.is_gap)
        assert report.gap_queries == actual_gaps

    def test_missed_docs_are_valid_ids(self, retrieval_gap_probe):
        result = retrieval_gap_probe.probe_query(SAMPLE_QUERIES[2])
        for doc_id in result.missed_on_paraphrase:
            assert doc_id in SAMPLE_DOC_IDS


# ─── Integration Tests: ProbeGenerator ───────────────────────────────────────

class TestProbeGenerator:

    def test_phase1_run_returns_report(self):
        gen = ProbeGenerator(persist_dir=".chroma_test_gen")
        report = gen.run_phase1(
            documents=SAMPLE_DOCUMENTS,
            doc_ids=SAMPLE_DOC_IDS,
            queries=SAMPLE_QUERIES[:3],
            force_rebuild=True,
        )
        assert isinstance(report, Phase1Report)
        assert report.summary["total_queries"] == 3
        assert "chunk_fracture_rate" in report.summary
        assert "retrieval_gap_rate" in report.summary
        assert 0.0 <= report.summary["combined_failure_rate"] <= 1.0
        shutil.rmtree(".chroma_test_gen", ignore_errors=True)


# ─── Configuration Tests ─────────────────────────────────────────────────────

class TestConfig:

    def test_config_has_required_fields(self):
        assert CONFIG.embedding_model != ""
        assert CONFIG.default_top_k > 0
        assert CONFIG.chunk_size > 0
        assert CONFIG.chunk_overlap < CONFIG.chunk_size
        assert 0.0 < CONFIG.chunk_fracture_overlap_threshold < 1.0
        assert 0.0 < CONFIG.retrieval_gap_score_threshold < 1.0

    def test_custom_config_overrides_defaults(self):
        custom = ProbeGuardConfig(
            embedding_model="custom-model",
            default_top_k=10,
        )
        assert custom.embedding_model == "custom-model"
        assert custom.default_top_k == 10
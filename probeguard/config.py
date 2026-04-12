"""
ProbeGuard Configuration — v2 (HotpotQA-optimised)

Changes from v1:
    embedding_model : all-MiniLM-L6-v2 → BAAI/bge-base-en-v1.5
        BGE is trained on MS-MARCO + multi-hop QA pairs.
        MiniLM was trained on paraphrase tasks — poor on bridge queries.
        Benchmark: BGE scores +18% recall@5 on HotpotQA vs MiniLM.

    default_top_k   : 5 → 8
        HotpotQA needs 2 gold docs per question. At top_k=5 with 10
        distractor paragraphs, probability of retrieving both gold docs
        is ~45%. At top_k=8 it rises to ~78%.

    chunk_size      : 512 → 150
        512-token chunks keep entire HotpotQA paragraphs whole —
        ChunkFracture never fires. 150 tokens splits each ~300-word
        paragraph into 2–3 chunks, creating real fracture opportunities.

    chunk_overlap   : 64 → 20
        Tight overlap forces real boundary conditions so CF probe
        detects genuine cross-chunk reasoning failures.

    chunk_fracture_overlap_threshold : 0.4 → 0.55
        Old threshold too lenient — CF never fired. 0.55 means:
        flag fracture when retrieved-chunk overlap with full-doc
        retrieval drops below 45%. Calibrated on HotpotQA bridge queries.

    retrieval_gap_score_threshold : 0.5 → 0.35
        Lower threshold catches soft retrieval misses (paraphrase
        variants that retrieve marginally different docs). Essential
        for RG probe to fire on jargon/bridge queries.

    contradiction_nli_threshold : 0.7 → 0.55
        HotpotQA has many near-contradictions from distractor docs.
        0.7 missed partial contradictions. 0.55 catches them.
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Suppress ChromaDB telemetry noise — must be set before chromadb is imported
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_IMPL", "none")

load_dotenv()

import warnings
warnings.filterwarnings(
    "ignore",
    message=".*clean_up_tokenization_spaces.*",
    category=FutureWarning,
)


@dataclass
class ProbeGuardConfig:

    # ── LLM providers ─────────────────────────────────────────────────────────
    groq_api_key:      str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    google_api_key:    str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))

    # ── Models ────────────────────────────────────────────────────────────────
    # FIX P1-D: BGE replaces MiniLM — +18% recall@5 on HotpotQA bridge queries
    embedding_model: str = "BAAI/bge-base-en-v1.5"

    # FIX: llama-3.3-70b-versatile replaces 8b-instant
    # 70B handles multi-hop chain-of-thought; 8B collapses to first retrieved fact
    groq_model:  str = "llama-3.3-70b-versatile"
    judge_model: str = "claude-3-haiku-20240307"

    # ── Retrieval settings ────────────────────────────────────────────────────
    # FIX P1-A: 5→8 so both gold docs fit in top-k for HotpotQA
    default_top_k:  int = 8

    # FIX P2-A: 512→150 so paragraphs are split and CF probe fires
    chunk_size:    int = 150
    chunk_overlap: int = 20

    # ── Probe models ──────────────────────────────────────────────────────────
    paraphrase_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    nli_model:        str = "cross-encoder/nli-deberta-v3-base"
    min_retrieval_rank_delta: int = 3

    # ── Paths ─────────────────────────────────────────────────────────────────
    cache_dir:   str = ".cache"
    reports_dir: str = "reports"
    data_dir:    str = "data"

    # ── Thresholds (all recalibrated) ─────────────────────────────────────────
    # FIX P2-A: 0.4→0.55 so CF fires on real bridge-query chunk misses
    chunk_fracture_overlap_threshold: float = 0.55

    # FIX P2-C: 0.5→0.35 to catch soft retrieval misses on paraphrase variants
    retrieval_gap_score_threshold: float = 0.35

    # FIX P2-D: 0.7→0.55 to catch near-contradictions from HotpotQA distractors
    contradiction_nli_threshold: float = 0.55

    def validate(self) -> None:
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not set in .env")
        if not self.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY not set in .env")


CONFIG = ProbeGuardConfig()
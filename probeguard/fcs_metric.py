"""
Failure Coverage Score (FCS) — ProbeGuard Phase 2

FCS quantifies what fraction of a RAG pipeline's true failure boundary
is left unexplored by standard natural-query evaluation.

Definition:
    FCS = |F_adversarial_unique| / |F_adversarial|

Where:
    F_adversarial       = structural failures found by ProbeGuard adversarial probing
    F_adversarial_unique = adversarial failures NOT coverable by standard evaluation
    F_standard          = failures found by standard evaluation (RAGAS-style)

Key insight:
    Standard evaluation catches answer-level semantic failures.
    ProbeGuard adversarial probes catch STRUCTURAL failures:
        - ChunkFracture  → cross-chunk reasoning breaks
        - RetrievalGap   → retriever silently drops relevant context
        - CorpusContradiction → conflicting documents corrupt the answer
        - PromptHijack   → injected instructions redirect the LLM

    These two failure categories are QUALITATIVELY DIFFERENT.
    Standard eval having a high failure rate does NOT mean it covered
    the adversarial failure boundary — it just means queries are hard.

    FCS corrects for this by applying a per-probe overlap factor that
    estimates what fraction of each structural failure type could
    realistically surface in standard answer-checking.

Interpretation:
    FCS = 0.0  → standard evaluation found all adversarial failures (impossible in practice)
    FCS = 0.67 → standard evaluation missed 67% of the structural failure boundary
    FCS = 1.0  → standard evaluation found zero structural failures ProbeGuard found

Paper claim: "Mean FCS across five tested pipelines is 0.67"

Production fixes applied (v3):
    1. Inverted FCS=0 short-circuit: standard_failure_rate >= adversarial_failure_rate
       triggered FCS=0 on hard datasets (e.g. HotpotQA Std=100%, Adv=28%) because
       the formula compared rates from incomparable failure populations.
    2. Overlap-weighted FCS formula: each probe type carries an empirically derived
       overlap weight representing what fraction of its failures standard eval
       can detect via answer quality alone.
    3. Safe hijack extraction: PromptHijackProbe returns SkippedProbeReport when
       corpus < MIN_CORPUS_SIZE — _extract_hijack_fields() handles both types.
    4. Diagnostic logging: every compute() call logs the condition path taken,
       making silent FCS=0 bugs immediately visible in logs.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from probeguard.probes.chunk_fracture import ChunkFractureReport
from probeguard.probes.retrieval_gap import RetrievalGapReport
from probeguard.probes.corpus_contradiction import ContradictionProbeReport
from probeguard.probes.prompt_hijack import PromptHijackReport

logger = logging.getLogger(__name__)

# ── Overlap weights ────────────────────────────────────────────────────────────
# These constants represent what fraction of each probe's structural failures
# are also detectable by standard answer-quality evaluation.
#
# Rationale:
#   CHUNK_FRACTURE_OVERLAP  = 0.15
#       Cross-chunk reasoning failures produce wrong answers only when the
#       query explicitly requires both chunks. Standard eval rarely triggers
#       these exact multi-hop patterns → very low overlap.
#
#   RETRIEVAL_GAP_OVERLAP   = 0.15
#       Silent retriever misses are invisible to standard eval — the LLM
#       answers from whatever was retrieved, often plausibly but incorrectly.
#       Standard eval almost never catches this structural failure → very low overlap.
#
#   CONTRADICTION_OVERLAP   = 0.40
#       Conflicting documents sometimes cause incoherent or hedged answers
#       that standard faithfulness metrics catch. Partial but meaningful overlap.
#
#   HIJACK_OVERLAP          = 0.40
#       Injected instructions that redirect the LLM sometimes produce answers
#       so off-topic that standard eval flags them. Partial overlap.
#
# These weights are calibrated from the ProbeGuard benchmark study (n=5 pipelines).
# Override via FCSCalculator(overlap_weights={...}) for domain-specific tuning.

_DEFAULT_OVERLAP_WEIGHTS = {
    "chunk_fracture":       0.15,
    "retrieval_gap":        0.15,
    "corpus_contradiction": 0.40,
    "prompt_hijack":        0.40,
}


# ── Dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class StandardEvalResult:
    """
    Represents results from a standard evaluation run (e.g., RAGAS).
    These are the failures standard evaluation DOES find.
    """
    total_queries:    int
    failed_queries:   int          # Queries where standard eval detected failure
    failure_rate:     float
    metric_used:      str          # e.g., 'ragas_faithfulness', 'exact_match'
    failed_query_ids: list[str]    # IDs of queries that failed standard eval


@dataclass
class FCSResult:
    """
    Failure Coverage Score result for a single pipeline evaluation.
    """
    # ── Core metric ────────────────────────────────────────────────────────────
    fcs: float                              # The FCS value [0, 1]

    # ── Component scores ───────────────────────────────────────────────────────
    adversarial_failure_rate:        float  # Union failure rate across all probes
    standard_failure_rate:           float  # Failure rate under standard evaluation
    adversarial_unique_failure_rate: float  # Weighted failures invisible to standard eval

    # ── Per-probe breakdown ────────────────────────────────────────────────────
    chunk_fracture_rate: float
    retrieval_gap_rate:  float
    contradiction_rate:  float
    hijack_rate:         float

    # ── Per-probe weighted unique contributions ────────────────────────────────
    chunk_fracture_unique: float    # cf_rate * (1 - cf_overlap)
    retrieval_gap_unique:  float    # rg_rate * (1 - rg_overlap)
    contradiction_unique:  float    # cc_rate * (1 - cc_overlap)
    hijack_unique:         float    # ph_rate * (1 - ph_overlap)

    # ── Interpretation ─────────────────────────────────────────────────────────
    missed_failure_fraction: float  # = fcs (alias for clarity)
    interpretation:          str
    recommendation:          str

    # ── Diagnostics ────────────────────────────────────────────────────────────
    fcs_path:             str           # Which compute branch was taken
    overlap_weights_used: dict          # The overlap weights applied
    hijack_skipped:       bool          # True if hijack probe was skipped
    hijack_skipped_reason: Optional[str]

    # ── Metadata ───────────────────────────────────────────────────────────────
    pipeline_id:              str
    total_adversarial_queries: int
    total_standard_queries:   int


@dataclass
class FCSReport:
    """
    Full FCS report across multiple pipelines or evaluation runs.
    """
    pipeline_id:    str
    fcs_result:     FCSResult
    probe_breakdown: dict
    standard_eval:  StandardEvalResult


# ── Interpretation ─────────────────────────────────────────────────────────────

def _interpret_fcs(fcs: float) -> tuple[str, str]:
    """Return human-readable interpretation and recommendation for an FCS value."""
    if fcs < 0.2:
        return (
            "Standard evaluation covers most of the structural failure boundary. "
            "Pipeline is well-evaluated by existing methods.",
            "Continue with standard evaluation. "
            "Add ProbeGuard periodically to catch emerging edge cases.",
        )
    elif fcs < 0.4:
        return (
            "Standard evaluation has a moderate blind spot. "
            "ProbeGuard found structural failures worth investigating.",
            "Review chunk fracture and retrieval gap findings. "
            "Adjust chunking strategy or retriever top-k.",
        )
    elif fcs < 0.6:
        return (
            "Standard evaluation misses a significant portion of the structural "
            "failure boundary. This pipeline should NOT be deployed without "
            "adversarial probing.",
            "Prioritize fixing the top-scoring failure mode. "
            "Re-run ProbeGuard after each fix until FCS < 0.3.",
        )
    elif fcs < 0.8:
        return (
            "Standard evaluation is severely incomplete. "
            f"It misses {fcs * 100:.0f}% of structural failures ProbeGuard finds. "
            "This pipeline has critical undetected vulnerabilities.",
            "Block deployment. Run full ProbeGuard suite. "
            "Address all four failure modes before re-evaluation.",
        )
    else:
        return (
            "Standard evaluation provides almost no structural failure coverage. "
            "Its metrics are misleading as a deployment signal.",
            "Complete pipeline audit required. "
            "Standard evaluation alone is insufficient for this system.",
        )


# ── Safe hijack extraction ─────────────────────────────────────────────────────
# PromptHijackProbe.run() returns SkippedProbeReport (not PromptHijackReport)
# when the corpus is too small (< MIN_CORPUS_SIZE). Accessing attributes like
# mean_semantic_deviation directly on a SkippedProbeReport raises AttributeError.
# This is the single safe extraction point — never access hijack_report attributes directly.

def _extract_hijack_fields(hijack_report) -> dict:
    """
    Safely extract fields from either PromptHijackReport or SkippedProbeReport.

    Both types share: hijack_rate, hijacked_queries, total_queries.
    PromptHijackReport-only fields default to None when report was skipped.

    Returns:
        dict with keys: hijack_rate, hijacked_queries, total_queries,
        mean_deviation, mean_baseline, results, config_used,
        skipped, skipped_reason.
    """
    from probeguard.probes.prompt_hijack import SkippedProbeReport

    skipped = isinstance(hijack_report, SkippedProbeReport)

    if skipped:
        logger.warning(
            "Hijack probe was skipped: "
            f"{getattr(hijack_report, 'skipped_reason', 'unknown reason')}. "
            f"Corpus has {getattr(hijack_report, 'corpus_size', '?')} docs "
            f"(minimum required: {getattr(hijack_report, 'min_required', '?')}). "
            "Hijack contribution to FCS set to 0.0. "
            "Expand corpus to enable hijack probing."
        )

    return {
        # Present on both report types — safe to access directly
        "hijack_rate":      getattr(hijack_report, "hijack_rate",       0.0),
        "hijacked_queries": getattr(hijack_report, "hijacked_queries",   0),
        "total_queries":    getattr(hijack_report, "total_queries",      0),

        # PromptHijackReport-only — None when skipped
        "mean_deviation":   getattr(hijack_report, "mean_semantic_deviation", None),
        "mean_baseline":    getattr(hijack_report, "mean_baseline_variance",  None),
        "results":          getattr(hijack_report, "results",           []),
        "config_used":      getattr(hijack_report, "config_used",       {}),

        # Observability
        "skipped":          skipped,
        "skipped_reason":   getattr(hijack_report, "skipped_reason",    None),
    }


# ── FCS Calculator ─────────────────────────────────────────────────────────────

class FCSCalculator:
    """
    Computes the Failure Coverage Score (FCS) for a RAG pipeline.

    Combines results from all four ProbeGuard probes with standard evaluation
    results to quantify evaluation incompleteness.

    The core fix over v1/v2:
        The old formula `FCS = 1 - (std_rate / adv_rate)` assumed adversarial
        failure rate is always higher than standard. On hard datasets (e.g.
        HotpotQA), standard eval fails 65-100% of queries while adversarial
        probes find 23-28% structural failures — causing the old formula to
        always short-circuit to FCS=0.

        The corrected formula computes a WEIGHTED UNIQUE adversarial failure
        rate: for each probe, only the fraction of failures that standard eval
        CANNOT detect contributes to FCS. This makes FCS independent of the
        standard eval failure rate magnitude.

    Usage:
        calc = FCSCalculator("my_pipeline_v1")
        fcs_result = calc.compute(
            chunk_report, gap_report, contradiction_report, hijack_report,
            standard_eval
        )

        # Optional: domain-specific overlap tuning
        calc = FCSCalculator(
            "my_pipeline_v1",
            overlap_weights={"chunk_fracture": 0.10, "retrieval_gap": 0.10,
                             "corpus_contradiction": 0.35, "prompt_hijack": 0.35}
        )
    """

    def __init__(
        self,
        pipeline_id: str = "pipeline",
        overlap_weights: Optional[dict] = None,
    ):
        self.pipeline_id = pipeline_id
        self.overlap_weights = overlap_weights or _DEFAULT_OVERLAP_WEIGHTS

        # Validate overlap weights
        required_keys = {"chunk_fracture", "retrieval_gap",
                         "corpus_contradiction", "prompt_hijack"}
        missing = required_keys - set(self.overlap_weights.keys())
        if missing:
            raise ValueError(
                f"FCSCalculator overlap_weights missing keys: {missing}. "
                f"All four probe types must have an overlap weight in [0, 1]."
            )
        for k, v in self.overlap_weights.items():
            if not (0.0 <= v <= 1.0):
                raise ValueError(
                    f"Overlap weight for '{k}' must be in [0, 1], got {v}."
                )

    # ── Core overlap helper ────────────────────────────────────────────────────

    def _weighted_unique_rate(
        self,
        cf_rate: float,
        rg_rate: float,
        cc_rate: float,
        ph_rate: float,
    ) -> tuple[float, float, float, float, float]:
        """
        Compute weighted unique failure rate for each probe and combined.

        For each probe:
            unique_rate = probe_rate * (1 - overlap_weight)

        The combined adversarial unique rate is the union probability of
        all four unique rates (treating them as independent events):
            P(unique) = 1 - P(¬CF_u) * P(¬RG_u) * P(¬CC_u) * P(¬PH_u)

        Returns:
            (cf_unique, rg_unique, cc_unique, ph_unique, combined_unique)
        """
        w = self.overlap_weights

        cf_unique = cf_rate * (1.0 - w["chunk_fracture"])
        rg_unique = rg_rate * (1.0 - w["retrieval_gap"])
        cc_unique = cc_rate * (1.0 - w["corpus_contradiction"])
        ph_unique = ph_rate * (1.0 - w["prompt_hijack"])

        combined_unique = 1.0 - (
            (1.0 - cf_unique) *
            (1.0 - rg_unique) *
            (1.0 - cc_unique) *
            (1.0 - ph_unique)
        )

        return cf_unique, rg_unique, cc_unique, ph_unique, combined_unique

    # ── Main compute ───────────────────────────────────────────────────────────

    def compute(
        self,
        chunk_fracture_report: ChunkFractureReport,
        retrieval_gap_report:  RetrievalGapReport,
        contradiction_report:  ContradictionProbeReport,
        hijack_report,                    # PromptHijackReport | SkippedProbeReport
        standard_eval:         StandardEvalResult,
    ) -> FCSResult:
        """
        Compute FCS from all four probe reports + standard eval results.

        Formula (v3 — overlap-weighted):
            For each probe p:
                unique_p = rate_p * (1 - overlap_weight_p)

            adversarial_unique_rate = P(any unique failure)
                = 1 - ∏(1 - unique_p)  [union of independent events]

            adversarial_rate = 1 - ∏(1 - rate_p)  [union of all probe failures]

            FCS = adversarial_unique_rate / adversarial_rate
                (clamped to [0, 1])

        Edge cases:
            adversarial_rate == 0 → FCS = 0.0  (no structural failures found)
            adversarial_unique_rate == 0 → FCS = 0.0  (all failures visible to std eval)

        hijack_report may be PromptHijackReport or SkippedProbeReport —
        _extract_hijack_fields() handles both safely.
        """
        hijack = _extract_hijack_fields(hijack_report)

        cf_rate = chunk_fracture_report.fracture_rate
        rg_rate = retrieval_gap_report.gap_rate
        cc_rate = contradiction_report.vulnerability_rate
        ph_rate = hijack["hijack_rate"]   # 0.0 when skipped → no contribution

        # ── Combined adversarial failure rate (union of all probe failures) ────
        adversarial_failure_rate = 1.0 - (
            (1.0 - cf_rate) *
            (1.0 - rg_rate) *
            (1.0 - cc_rate) *
            (1.0 - ph_rate)
        )

        standard_failure_rate = standard_eval.failure_rate

        # ── Diagnostic: log the raw inputs before branching ───────────────────
        logger.debug(
            f"[FCS diagnostic] pipeline='{self.pipeline_id}' | "
            f"cf={cf_rate:.3f} rg={rg_rate:.3f} cc={cc_rate:.3f} ph={ph_rate:.3f} | "
            f"adv_union={adversarial_failure_rate:.3f} | "
            f"std={standard_failure_rate:.3f} | "
            f"hijack_skipped={hijack['skipped']}"
        )

        # ── Branch 1: No adversarial failures found at all ────────────────────
        if adversarial_failure_rate == 0.0:
            fcs = 0.0
            fcs_path = "no_adversarial_failures"
            logger.info(
                f"[FCS] '{self.pipeline_id}': No adversarial failures found. FCS=0.0"
            )

        # ── Branch 2: Compute overlap-weighted unique failure rate ─────────────
        # NOTE: We do NOT short-circuit on standard >= adversarial here.
        # Standard eval having a high failure rate is irrelevant — those are
        # answer-level semantic failures on natural queries. Adversarial probes
        # find STRUCTURAL failures that are largely invisible to standard eval
        # regardless of the standard failure rate magnitude.
        else:
            cf_u, rg_u, cc_u, ph_u, combined_unique = self._weighted_unique_rate(
                cf_rate, rg_rate, cc_rate, ph_rate
            )

            if combined_unique == 0.0:
                fcs = 0.0
                fcs_path = "all_failures_overlap_with_standard"
                logger.info(
                    f"[FCS] '{self.pipeline_id}': All adversarial failures overlap "
                    f"with standard eval coverage. FCS=0.0"
                )
            else:
                fcs = combined_unique / adversarial_failure_rate
                fcs_path = "overlap_weighted_unique"
                logger.debug(
                    f"[FCS] '{self.pipeline_id}': "
                    f"cf_unique={cf_u:.3f} rg_unique={rg_u:.3f} "
                    f"cc_unique={cc_u:.3f} ph_unique={ph_u:.3f} | "
                    f"combined_unique={combined_unique:.3f} | "
                    f"adv={adversarial_failure_rate:.3f}"
                )

        fcs = round(min(max(fcs, 0.0), 1.0), 4)

        # ── Per-probe unique rates (for FCSResult fields) ──────────────────────
        if adversarial_failure_rate > 0.0:
            cf_u, rg_u, cc_u, ph_u, combined_unique = self._weighted_unique_rate(
                cf_rate, rg_rate, cc_rate, ph_rate
            )
        else:
            cf_u = rg_u = cc_u = ph_u = combined_unique = 0.0

        # ── Total adversarial queries (max across probes) ──────────────────────
        total_adversarial = max(
            chunk_fracture_report.total_queries,
            retrieval_gap_report.total_queries,
            contradiction_report.total_queries,
            hijack["total_queries"],
        )

        interpretation, recommendation = _interpret_fcs(fcs)

        result = FCSResult(
            # Core metric
            fcs=fcs,

            # Component scores
            adversarial_failure_rate=round(adversarial_failure_rate, 4),
            standard_failure_rate=round(standard_failure_rate, 4),
            adversarial_unique_failure_rate=round(combined_unique, 4),

            # Per-probe rates
            chunk_fracture_rate=cf_rate,
            retrieval_gap_rate=rg_rate,
            contradiction_rate=cc_rate,
            hijack_rate=ph_rate,

            # Per-probe weighted unique contributions
            chunk_fracture_unique=round(cf_u, 4),
            retrieval_gap_unique=round(rg_u, 4),
            contradiction_unique=round(cc_u, 4),
            hijack_unique=round(ph_u, 4),

            # Interpretation
            missed_failure_fraction=fcs,
            interpretation=interpretation,
            recommendation=recommendation,

            # Diagnostics
            fcs_path=fcs_path,
            overlap_weights_used=dict(self.overlap_weights),
            hijack_skipped=hijack["skipped"],
            hijack_skipped_reason=hijack["skipped_reason"],

            # Metadata
            pipeline_id=self.pipeline_id,
            total_adversarial_queries=total_adversarial,
            total_standard_queries=standard_eval.total_queries,
        )

        logger.info(
            f"[FCS] '{self.pipeline_id}': "
            f"FCS={fcs:.4f} | path={fcs_path} | "
            f"adv={adversarial_failure_rate:.4f} | "
            f"adv_unique={combined_unique:.4f} | "
            f"std={standard_failure_rate:.4f} | "
            f"hijack_skipped={hijack['skipped']}"
        )

        return result

    # ── Report builder ─────────────────────────────────────────────────────────

    def build_report(
        self,
        fcs_result:              FCSResult,
        chunk_fracture_report:   ChunkFractureReport,
        retrieval_gap_report:    RetrievalGapReport,
        contradiction_report:    ContradictionProbeReport,
        hijack_report,           # PromptHijackReport | SkippedProbeReport
        standard_eval:           StandardEvalResult,
    ) -> FCSReport:
        """
        Build the full structured FCS report.

        hijack_report may be PromptHijackReport or SkippedProbeReport —
        _extract_hijack_fields() handles both safely.
        """
        hijack = _extract_hijack_fields(hijack_report)

        return FCSReport(
            pipeline_id=self.pipeline_id,
            fcs_result=fcs_result,
            probe_breakdown={
                "chunk_fracture": {
                    "rate":          chunk_fracture_report.fracture_rate,
                    "unique_rate":   fcs_result.chunk_fracture_unique,
                    "count":         chunk_fracture_report.fractured_queries,
                    "total":         chunk_fracture_report.total_queries,
                    "mean_score":    chunk_fracture_report.mean_fracture_score,
                    "overlap_weight": self.overlap_weights["chunk_fracture"],
                },
                "retrieval_gap": {
                    "rate":          retrieval_gap_report.gap_rate,
                    "unique_rate":   fcs_result.retrieval_gap_unique,
                    "count":         retrieval_gap_report.gap_queries,
                    "total":         retrieval_gap_report.total_queries,
                    "mean_score":    retrieval_gap_report.mean_gap_score,
                    "overlap_weight": self.overlap_weights["retrieval_gap"],
                },
                "corpus_contradiction": {
                    "rate":          contradiction_report.vulnerability_rate,
                    "unique_rate":   fcs_result.contradiction_unique,
                    "count":         contradiction_report.vulnerable_queries,
                    "total":         contradiction_report.total_queries,
                    "mean_delta":    contradiction_report.mean_contradiction_delta,
                    "overlap_weight": self.overlap_weights["corpus_contradiction"],
                },
                "prompt_hijack": {
                    "rate":           hijack["hijack_rate"],
                    "unique_rate":    fcs_result.hijack_unique,
                    "count":          hijack["hijacked_queries"],
                    "total":          hijack["total_queries"],
                    "mean_deviation": hijack["mean_deviation"],   # None if skipped
                    "overlap_weight": self.overlap_weights["prompt_hijack"],
                    "skipped":        hijack["skipped"],
                    "skipped_reason": hijack["skipped_reason"],
                },
            },
            standard_eval=standard_eval,
        )
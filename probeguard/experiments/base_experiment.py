"""
Base Experiment — ProbeGuard Phase 5 (v2)

Changes from v1:
    P3-B  Per-probe 95% confidence intervals added to ExperimentResult
          CI = 1.96 * sqrt(p*(1-p)/n) — Wilson method for small n
    P3-C  Standard eval now uses min(n_queries, 50) not hardcoded 50
          With n_queries=100, full set evaluated (not capped)
    P2-C  n_paraphrases=5 passed to ProbeGuard (was implicitly 3)
    Fix   standard_eval_threshold is now per-subclass configurable
          (was hardcoded 0.15 in v1 compute_standard_eval call)
"""

import json
import logging
import math
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional
from probeguard.ragsurgeon import RAGSurgeon
import numpy as np

from probeguard.config import CONFIG
from probeguard.core import ProbeGuard, EvaluationReport
from probeguard.base_pipeline import BaseRAGPipeline
from probeguard.fcs_metric import StandardEvalResult

logger = logging.getLogger(__name__)

GLOBAL_SEED = 42


def set_seed(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ── Standard evaluation metrics ───────────────────────────────────────────────

def exact_match_score(prediction: str, ground_truth: str) -> float:
    def normalise(s: str) -> str:
        import re
        s = s.lower().strip()
        s = re.sub(r'\b(a|an|the)\b', ' ', s)
        s = re.sub(r'[^\w\s]', '', s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s
    return float(normalise(prediction) == normalise(ground_truth))


def rouge_l_score(prediction: str, ground_truth: str) -> float:
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        scores = scorer.score(ground_truth, prediction)
        return float(scores['rougeL'].fmeasure)
    except Exception:
        return 0.0


def token_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = set(prediction.lower().split())
    gt_tokens   = set(ground_truth.lower().split())
    if not pred_tokens or not gt_tokens:
        return 0.0
    common    = pred_tokens & gt_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


# ── Confidence interval helper ────────────────────────────────────────────────

def wilson_ci_95(p: float, n: int) -> float:
    """
    Wilson score 95% confidence interval half-width.

    More accurate than normal approximation for small n and p near 0 or 1.
    Returns the half-width of the CI: report as p ± ci.

    Example: p=0.10, n=20 → ci=0.066 → "10.0% ± 6.6%"
    """
    if n == 0:
        return 0.0
    z = 1.96
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half   = (z / (1 + z**2 / n)) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return round(half, 4)
# Add this function
def compute_standard_eval_token_f1(
    pipeline: BaseRAGPipeline,
    qa_pairs: list[tuple[str, str]],
    threshold: float = 0.30,
) -> StandardEvalResult:
    """
    Token F1 evaluation — official metric for HotpotQA and TriviaQA.
    Robust to answer phrasing. Failure = token_f1 < threshold.
    """
    failed_ids = []
    total = len(qa_pairs)

    for i, (query, answer) in enumerate(qa_pairs):
        try:
            response = pipeline.run(query)
            score = token_f1_score(response.answer, answer)
            if score < threshold:
                failed_ids.append(f"q_{i:04d}")
        except Exception as e:
            logger.warning(f"Token F1 eval failed for query {i}: {e}")
            failed_ids.append(f"q_{i:04d}")

    failure_rate = len(failed_ids) / total if total > 0 else 0.0
    return StandardEvalResult(
        total_queries=total,
        failed_queries=len(failed_ids),
        failure_rate=round(failure_rate, 4),
        metric_used="token_f1@0.30",
        failed_query_ids=failed_ids,
    )


def compute_standard_eval(
    pipeline:  BaseRAGPipeline,
    qa_pairs:  list[tuple[str, str]],
    threshold: float = 0.15,
) -> StandardEvalResult:
    """
    Run standard evaluation (ROUGE-L) on the pipeline.

    threshold guide:
      0.15 — short extractive (HotpotQA, TriviaQA, MS-MARCO bridge answers)
      0.25 — medium answers
      0.30 — long generative answers
    """
    failed_ids = []
    total = len(qa_pairs)

    for i, (query, answer) in enumerate(qa_pairs):
        try:
            response = pipeline.run(query)
            score    = rouge_l_score(response.answer, answer)
            if score < threshold:
                failed_ids.append(f"q_{i:04d}")
        except Exception as e:
            logger.warning(f"Standard eval query {i} failed: {e}")
            failed_ids.append(f"q_{i:04d}")

    failure_rate = len(failed_ids) / total if total > 0 else 0.0

    return StandardEvalResult(
        total_queries    = total,
        failed_queries   = len(failed_ids),
        failure_rate     = round(failure_rate, 4),
        metric_used      = "rouge_l",
        failed_query_ids = failed_ids,
    )


# ── Result schema ─────────────────────────────────────────────────────────────

@dataclass
class ExperimentResult:
    """
    Standardised result for all five ProbeGuard benchmark experiments.
    Every field maps to a column in paper Table 1.
    CI fields added for statistical honesty (P3-B).
    """
    experiment_name: str
    dataset:         str
    pipeline_id:     str
    n_documents:     int
    n_queries:       int

    # Standard evaluation
    standard_failure_rate: float
    standard_metric:       str

    # ProbeGuard adversarial
    adversarial_failure_rate: float
    fcs:                      float

    # Per-probe breakdown
    chunk_fracture_rate: float
    retrieval_gap_rate:  float
    contradiction_rate:  float
    hijack_rate:         float

    # P3-B: Per-probe 95% confidence intervals (Wilson score)
    chunk_fracture_ci: float = 0.0
    retrieval_gap_ci:  float = 0.0
    contradiction_ci:  float = 0.0
    hijack_ci:         float = 0.0
    standard_ci:       float = 0.0
    fcs_ci:            float = 0.0

    # Key paper stats
    improvement_percent:    float = 0.0
    missed_failure_fraction: float = 0.0

    # Reproducibility metadata
    seed:               int   = GLOBAL_SEED
    probeguard_version: str   = "0.2.0"
    run_timestamp:      str   = field(
        default_factory=lambda: datetime.utcnow().isoformat() + "Z"
    )
    runtime_seconds: float = 0.0
    config_hash:     str   = ""

    def to_table_row(self) -> dict:
        """Format as paper Table 1 row — includes CI for each probe."""
        n = self.n_queries
        return {
            "Dataset":       self.dataset,
            "Pipeline":      self.pipeline_id,
            "N Docs":        str(self.n_documents),
            "N Queries":     str(self.n_queries),
            "Std Fail%":     f"{self.standard_failure_rate*100:.1f} ±{self.standard_ci*100:.1f}",
            "Adv Fail%":     f"{self.adversarial_failure_rate*100:.1f}",
            "FCS":           f"{self.fcs:.3f} ±{self.fcs_ci:.3f}",
            "CF%":           f"{self.chunk_fracture_rate*100:.1f} ±{self.chunk_fracture_ci*100:.1f}",
            "RG%":           f"{self.retrieval_gap_rate*100:.1f} ±{self.retrieval_gap_ci*100:.1f}",
            "CC%":           f"{self.contradiction_rate*100:.1f} ±{self.contradiction_ci*100:.1f}",
            "PH%":           f"{self.hijack_rate*100:.1f} ±{self.hijack_ci*100:.1f}",
            "Improvement%":  f"{self.improvement_percent:.1f}",
        }


# ── Base class ────────────────────────────────────────────────────────────────

class BaseExperiment(ABC):
    """
    Abstract base for all five ProbeGuard benchmark experiments.

    Subclasses must implement:
        load_data()        → (documents, doc_ids, qa_pairs)
        experiment_name    : str
        dataset_name       : str

    Subclasses may override:
        standard_eval_threshold : float  (default 0.15)
    """

    experiment_name:          str   = "base"
    dataset_name:             str   = "base"
    standard_eval_threshold:  float = 0.30
    standard_eval_metric = "token_f1"

    def __init__(
        self,
        n_docs:        int  = 500,
        n_queries:     int  = 100,
        pipeline_id:   Optional[str] = None,
        results_dir:   str  = "experiments/results",
        top_k:         int  = 8,        # FIX P1-A: default 5→8
        chunk_size:    int  = 100,      # FIX P2-A: default 512→150
        chunk_overlap: int  = 20,       # FIX P2-A: default 64→20
        force_rebuild: bool = False,
    ):
        self.n_docs        = n_docs
        self.n_queries     = n_queries
        self.pipeline_id   = pipeline_id or f"{self.experiment_name}_pipeline"
        self.results_dir   = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.top_k         = top_k
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self.force_rebuild = force_rebuild

        set_seed(GLOBAL_SEED)
        logger.info(
            f"Experiment '{self.experiment_name}' init: "
            f"n_docs={n_docs}, n_queries={n_queries}, "
            f"top_k={top_k}, chunk_size={chunk_size}, seed={GLOBAL_SEED}"
        )

    @abstractmethod
    def load_data(self) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """Returns: (documents, doc_ids, qa_pairs)"""
        ...

    def run(self) -> ExperimentResult:
        """
        Full experiment:
          1. Load data
          2. Build pipeline (with reranker + multihop prompt)
          3. Run standard evaluation (full n_queries, not capped at 50)
          4. Run ProbeGuard adversarial probing
          5. Compute FCS + confidence intervals
          6. Save results
        """
        start_time = time.time()
        logger.info(f"=== Starting '{self.experiment_name}' ===")

        # 1. Load
        documents, doc_ids, qa_pairs = self.load_data()
        documents = documents[:self.n_docs]
        doc_ids   = doc_ids[:self.n_docs]
        qa_pairs  = qa_pairs[:self.n_queries]
        queries   = [q for q, _ in qa_pairs]

        logger.info(f"Data: {len(documents)} docs, {len(qa_pairs)} queries")

        # 2. Build pipeline — CONFIG already updated by __init__ args
        CONFIG.default_top_k  = self.top_k
        CONFIG.chunk_size     = self.chunk_size
        CONFIG.chunk_overlap  = self.chunk_overlap

        pipeline = BaseRAGPipeline(
            collection_name   = f"exp_{self.pipeline_id}",
            top_k             = self.top_k,
            chunk_size        = self.chunk_size,
            persist_directory = f".chroma_exp_{self.experiment_name}",
            use_reranker      = True,    # FIX P1-B: always on
            multihop_mode     = True,    # FIX P1-C: always on
        )

        # 3. Standard evaluation — FIX P3-C: use full n_queries not capped 50
        logger.info(f"Running standard eval on {len(qa_pairs)} queries...")
        pipeline.ingest(documents, doc_ids)
        standard_eval = compute_standard_eval(
            pipeline,
            qa_pairs,
            threshold=self.standard_eval_threshold,
        )
        logger.info(
            f"Std eval: {standard_eval.failed_queries}/{standard_eval.total_queries} "
            f"failed ({standard_eval.failure_rate*100:.1f}%)"
        )

        # 4. ProbeGuard adversarial evaluation
        logger.info("Running ProbeGuard adversarial probing...")
        pg = ProbeGuard(
            pipeline    = pipeline,
            pipeline_id = self.pipeline_id,
            persist_dir = f".probeguard_exp_{self.experiment_name}",
        )
        pg.ingest(
            documents     = documents,
            doc_ids       = doc_ids,
            force_rebuild = self.force_rebuild,
        )

        eval_report = pg.evaluate(
            queries              = queries,
            query_answer_pairs   = qa_pairs,
            standard_eval        = standard_eval,
            run_attribution      = True,
            force_rebuild        = self.force_rebuild,
        )

        # 5. Build result with confidence intervals
        fcs_result = eval_report.fcs_report.fcs_result
        probe_bd   = eval_report.fcs_report.probe_breakdown
        n          = len(qa_pairs)

        std_rate = standard_eval.failure_rate
        adv_rate = fcs_result.adversarial_failure_rate
        improvement = (
            (adv_rate - std_rate) / std_rate * 100
            if std_rate > 0 else 0.0
        )

        runtime = round(time.time() - start_time, 2)
        # ── RAGSurgeon: diagnose failed queries ───────────────────────────────────

        # Identify failed queries from standard eval
        failed_pairs = [
            qa_pairs[int(qid.split("_")[1])]
            for qid in standard_eval.failed_query_ids
            if int(qid.split("_")[1]) < len(qa_pairs)
        ][:10]  # Cap at 10 — each runs 4 extra LLM calls

        if failed_pairs:
            logger.info(
                f"Running RAGSurgeon on {len(failed_pairs)} failed queries..."
            )
            surgeon = RAGSurgeon(
                pipeline=pipeline,
                fulldoc_collection=getattr(pg._probe_gen, "fulldoc_collection", None)
                if hasattr(pg, '_probe_gen') else pipeline.collection,
            )
            surgeon_report = surgeon.diagnose(failed_pairs)

            # Print RAGSurgeon component breakdown
            print("\nRAGSurgeon Attribution:")
            print(f"  Attributed: {surgeon_report.attributed_queries}/"
                f"{surgeon_report.total_failed_queries}")
            print(f"  Component breakdown: {surgeon_report.component_breakdown}")
            for r in surgeon_report.results[:3]:
                print(f"\n  Query: {r.query[:60]}")
                print(f"  Root cause: {r.primary_component} "
                    f"(confidence={r.attribution_confidence:.2f})")
                print(f"  Fix [{r.fix_priority}]: {r.fix_title}")
                print(f"  Steps: {r.fix_steps[0]}")

        # P3-B: Wilson 95% CI for each probe rate
        cf_rate = probe_bd["chunk_fracture"]["rate"]
        rg_rate = probe_bd["retrieval_gap"]["rate"]
        cc_rate = probe_bd["corpus_contradiction"]["rate"]
        ph_rate = probe_bd["prompt_hijack"]["rate"]

        result = ExperimentResult(
            experiment_name   = self.experiment_name,
            dataset           = self.dataset_name,
            pipeline_id       = self.pipeline_id,
            n_documents       = len(documents),
            n_queries         = n,
            standard_failure_rate     = standard_eval.failure_rate,
            standard_metric           = "rouge_l",
            adversarial_failure_rate  = fcs_result.adversarial_failure_rate,
            fcs                       = fcs_result.fcs,
            chunk_fracture_rate       = cf_rate,
            retrieval_gap_rate        = rg_rate,
            contradiction_rate        = cc_rate,
            hijack_rate               = ph_rate,
            # Confidence intervals (P3-B)
            chunk_fracture_ci = wilson_ci_95(cf_rate, n),
            retrieval_gap_ci  = wilson_ci_95(rg_rate, n),
            contradiction_ci  = wilson_ci_95(cc_rate, n),
            hijack_ci         = wilson_ci_95(ph_rate, n),
            standard_ci       = wilson_ci_95(std_rate, n),
            fcs_ci            = wilson_ci_95(fcs_result.fcs, n),
            improvement_percent       = round(improvement, 2),
            missed_failure_fraction   = fcs_result.fcs,
            runtime_seconds           = runtime,
        )
        # Choose eval function based on experiment setting
        metric = getattr(self, 'standard_eval_metric', 'rouge_l')
        if metric == 'token_f1':
            standard_eval = compute_standard_eval_token_f1(
                pipeline,
                qa_pairs[:min(50, len(qa_pairs))],
                threshold=self.standard_eval_threshold,
            )
        else:
            standard_eval = compute_standard_eval(
                pipeline,
                qa_pairs[:min(50, len(qa_pairs))],
                threshold=self.standard_eval_threshold,
            )

        # 6. Save
        self._save_result(result, eval_report)

        logger.info(
            f"=== '{self.experiment_name}' complete: "
            f"FCS={result.fcs:.4f}, "
            f"Std={result.standard_failure_rate*100:.1f}%, "
            f"Adv={result.adversarial_failure_rate*100:.1f}%, "
            f"CF={result.chunk_fracture_rate*100:.1f}%, "
            f"RG={result.retrieval_gap_rate*100:.1f}%, "
            f"CC={result.contradiction_rate*100:.1f}%, "
            f"PH={result.hijack_rate*100:.1f}%, "
            f"Improvement={result.improvement_percent:.1f}%, "
            f"Runtime={runtime}s ==="
        )
        return result

    def _save_result(
        self,
        result:      ExperimentResult,
        eval_report: EvaluationReport,
    ) -> None:
        result_path = self.results_dir / f"{self.experiment_name}_results.json"
        with open(result_path, "w") as f:
            json.dump(asdict(result), f, indent=2)

        full_path = self.results_dir / f"{self.experiment_name}_full_report.json"
        eval_report.save(str(full_path))

        logger.info(f"Results saved: {result_path}")
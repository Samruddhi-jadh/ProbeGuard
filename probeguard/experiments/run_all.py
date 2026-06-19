"""
Run All Experiments — ProbeGuard Phase 5

Executes all five benchmark experiments sequentially,
then aggregates results into Table 1.

Usage:
  python experiments/run_all.py              # Full run (all 5 benchmarks)
  python experiments/run_all.py --fast       # Fast mode (100 docs, 20 queries each)
  python experiments/run_all.py --skip hotpotqa triviaqa  # Skip specific
  python experiments/run_all.py --only legal biomedical   # Run specific only
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from probeguard.experiments.hotpotqa_eval import HotpotQAExperiment
from probeguard.experiments.triviaqa_eval import TriviaQAExperiment
from probeguard.experiments.msmarco_eval import MSMARCOExperiment
from probeguard.experiments.legal_corpus_eval import LegalCorpusExperiment
from probeguard.experiments.biomedical_corpus_eval import BiomedicalCorpusExperiment
from probeguard.experiments.results_analyzer import (
    load_results, build_table1, validate_claims,
    compute_summary_stats, print_table, save_csv,
)

ALL_EXPERIMENTS = {
    "hotpotqa": HotpotQAExperiment,
    "triviaqa": TriviaQAExperiment,
    "msmarco": MSMARCOExperiment,
    "legal": LegalCorpusExperiment,
    "biomedical": BiomedicalCorpusExperiment,
}

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Run all ProbeGuard benchmark experiments"
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Fast mode: 100 docs, 20 queries per benchmark (~10 min total)"
    )
    parser.add_argument(
        "--n-docs", type=int, default=500,
        help="Documents per benchmark (default: 500)"
    )
    parser.add_argument(
        "--n-queries", type=int, default=100,
        help="Queries per benchmark (default: 100)"
    )
    parser.add_argument(
        "--skip", nargs="+", choices=list(ALL_EXPERIMENTS.keys()),
        default=[],
        help="Experiments to skip"
    )
    parser.add_argument(
        "--only", nargs="+", choices=list(ALL_EXPERIMENTS.keys()),
        default=[],
        help="Run only these experiments"
    )
    parser.add_argument(
        "--results-dir", default="experiments/results",
        help="Directory to save results"
    )
    parser.add_argument(
        "--force-rebuild", action="store_true",
        help="Force rebuild all probe indices"
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    n_docs = 100 if args.fast else args.n_docs
    n_queries = 20 if args.fast else args.n_queries

    # Determine which experiments to run
    to_run = list(ALL_EXPERIMENTS.keys())
    if args.only:
        to_run = [e for e in to_run if e in args.only]
    to_run = [e for e in to_run if e not in args.skip]

    print(f"\n{'='*70}")
    print(f"ProbeGuard — Running {len(to_run)} Benchmark Experiments")
    print(f"{'='*70}")
    print(f"  Mode     : {'FAST' if args.fast else 'FULL'}")
    print(f"  N Docs   : {n_docs} per benchmark")
    print(f"  N Queries: {n_queries} per benchmark")
    print(f"  Benchmarks: {', '.join(to_run)}")
    print(f"  Results  : {args.results_dir}")
    print(f"{'='*70}\n")

    wall_start = time.time()
    results_summary = []
    failed = []

    for exp_name in to_run:
        ExperimentClass = ALL_EXPERIMENTS[exp_name]
        print(f"\n[{to_run.index(exp_name)+1}/{len(to_run)}] Running: {exp_name}")
        print("-" * 40)

        try:
            exp = ExperimentClass(
                n_docs=n_docs,
                n_queries=n_queries,
                results_dir=args.results_dir,
                force_rebuild=args.force_rebuild,
            )
            result = exp.run()
            results_summary.append(result)

            print(f"  ✓ Complete: FCS={result.fcs:.3f} | "
                  f"Improvement={result.improvement_percent:.1f}% | "
                  f"Runtime={result.runtime_seconds:.0f}s")

        except Exception as e:
            failed.append(exp_name)
            logger.error(f"Experiment '{exp_name}' failed: {e}")
            print(f"  ✗ FAILED: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()

    # Aggregate results
    total_runtime = round(time.time() - wall_start, 1)
    print(f"\n{'='*70}")
    print(f"All experiments complete. Total runtime: {total_runtime}s")
    print(f"{'='*70}\n")

    # Load and display Table 1
    all_results = load_results(args.results_dir)
    if all_results:
        rows = build_table1(all_results)
        stats = compute_summary_stats(rows)
        claims = validate_claims(rows)

        print("TABLE 1 — ProbeGuard Benchmark Results\n")
        print_table(rows)

        print(f"\nKey Statistics:")
        print(f"  Mean FCS              : {stats.get('mean_fcs', 0):.3f}")
        print(f"  Mean Improvement%     : {stats.get('mean_improvement_percent', 0):.1f}%")
        print(f"  Mean Adversarial Fail : {stats.get('mean_adversarial_failure_rate', 0)*100:.1f}%")
        print(f"  Mean Standard Fail    : {stats.get('mean_standard_failure_rate', 0)*100:.1f}%")

        # Save combined summary
        out_path = Path(args.results_dir) / "table1_summary.json"
        with open(out_path, "w") as f:
            json.dump({
                "table1": rows,
                "stats": stats,
                "claims": claims,
                "total_runtime_seconds": total_runtime,
                "experiments_run": to_run,
                "experiments_failed": failed,
            }, f, indent=2)

        csv_path = Path(args.results_dir) / "table1_summary.csv"
        save_csv(rows, str(csv_path))

        print(f"\nTable 1 saved:")
        print(f"  {out_path}")
        print(f"  {csv_path}")

    if failed:
        print(f"\nFailed experiments: {failed}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
Results Analyzer — ProbeGuard Phase 5

Aggregates all five experiment results into:
  1. Paper Table 1 (JSON + CSV)
  2. Claim validation report (are paper claims supported?)
  3. LaTeX table source

Run:
  python experiments/results_analyzer.py
  python experiments/results_analyzer.py --results-dir experiments/results
"""

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

EXPERIMENT_FILES = [
    "hotpotqa_results.json",
    "triviaqa_results.json",
    "msmarco_results.json",
    "legal_corpus_results.json",
    "biomedical_corpus_results.json",
]

# Paper claims to validate
PAPER_CLAIMS = {
    "mean_fcs_gte_0_5": {
        "description": "Mean FCS across five pipelines >= 0.50",
        "check": lambda rows: sum(r["fcs"] for r in rows) / len(rows) >= 0.50,
    },
    "adversarial_finds_more_failures": {
        "description": "Adversarial failure rate > standard in all 5 benchmarks",
        "check": lambda rows: all(
            r["adversarial_failure_rate"] >= r["standard_failure_rate"]
            for r in rows
        ),
    },
    "chunk_fracture_highest_in_hotpotqa": {
        "description": "HotpotQA has highest chunk fracture rate",
        "check": lambda rows: (
            any(r["dataset"] == "HotpotQA" for r in rows) and
            max(
                (r["chunk_fracture_rate"] for r in rows
                 if r["dataset"] == "HotpotQA"),
                default=0,
            ) >= max(
                (r["chunk_fracture_rate"] for r in rows
                 if r["dataset"] != "HotpotQA"),
                default=0,
            )
        ),
    },
    "mean_improvement_gt_20pct": {
        "description": "Mean improvement% (adversarial vs standard) > 20%",
        "check": lambda rows: (
            sum(r["improvement_percent"] for r in rows) / len(rows) > 20.0
            if rows else False
        ),
    },
}


def load_results(results_dir: str) -> list[dict]:
    """Load all five experiment result files."""
    p = Path(results_dir)
    results = []
    for fname in EXPERIMENT_FILES:
        fpath = p / fname
        if fpath.exists():
            with open(fpath) as f:
                data = json.load(f)
            results.append(data)
            logger.info(f"Loaded: {fname}")
        else:
            logger.warning(f"Missing result file: {fpath}")
    return results


def build_table1(results: list[dict]) -> list[dict]:
    """Build Table 1 rows from experiment results."""
    rows = []
    for r in results:
        rows.append({
            "Dataset": r.get("dataset", "unknown"),
            "Pipeline": r.get("pipeline_id", "unknown"),
            "N Docs": r.get("n_documents", 0),
            "N Queries": r.get("n_queries", 0),
            "Std Fail%": round(r.get("standard_failure_rate", 0) * 100, 1),
            "Adv Fail%": round(r.get("adversarial_failure_rate", 0) * 100, 1),
            "FCS": round(r.get("fcs", 0), 3),
            "CF%": round(r.get("chunk_fracture_rate", 0) * 100, 1),
            "RG%": round(r.get("retrieval_gap_rate", 0) * 100, 1),
            "CC%": round(r.get("contradiction_rate", 0) * 100, 1),
            "PH%": round(r.get("hijack_rate", 0) * 100, 1),
            "Improvement%": round(r.get("improvement_percent", 0), 1),
            # Raw for claim validation
            "fcs": r.get("fcs", 0),
            "adversarial_failure_rate": r.get("adversarial_failure_rate", 0),
            "standard_failure_rate": r.get("standard_failure_rate", 0),
            "chunk_fracture_rate": r.get("chunk_fracture_rate", 0),
            "improvement_percent": r.get("improvement_percent", 0),
            "dataset": r.get("dataset", ""),
        })
    return rows


def validate_claims(rows: list[dict]) -> dict:
    """Validate paper claims against experiment results."""
    validation = {}
    for claim_id, claim in PAPER_CLAIMS.items():
        try:
            passed = claim["check"](rows)
        except Exception as e:
            passed = False
            logger.warning(f"Claim '{claim_id}' check failed: {e}")
        validation[claim_id] = {
            "description": claim["description"],
            "passed": passed,
            "status": "PASS" if passed else "FAIL",
        }
    return validation


def compute_summary_stats(rows: list[dict]) -> dict:
    """Compute summary statistics across all benchmarks."""
    if not rows:
        return {}
    return {
        "n_benchmarks": len(rows),
        "mean_fcs": round(sum(r["fcs"] for r in rows) / len(rows), 4),
        "mean_adversarial_failure_rate": round(
            sum(r["adversarial_failure_rate"] for r in rows) / len(rows), 4
        ),
        "mean_standard_failure_rate": round(
            sum(r["standard_failure_rate"] for r in rows) / len(rows), 4
        ),
        "mean_improvement_percent": round(
            sum(r["improvement_percent"] for r in rows) / len(rows), 2
        ),
        "mean_chunk_fracture_rate": round(
            sum(r["chunk_fracture_rate"] for r in rows) / len(rows), 4
        ),
        "max_fcs": round(max(r["fcs"] for r in rows), 4),
        "min_fcs": round(min(r["fcs"] for r in rows), 4),
    }


def generate_latex_table(rows: list[dict]) -> str:
    """Generate LaTeX table source for the paper."""
    display_cols = [
        "Dataset", "Std Fail%", "Adv Fail%", "FCS",
        "CF%", "RG%", "CC%", "PH%", "Improvement%"
    ]
    col_spec = "l" + "r" * (len(display_cols) - 1)
    header = " & ".join(display_cols) + r" \\"

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\small",
        r"\caption{ProbeGuard Benchmark Results: Adversarial Failure Coverage "
        r"vs Standard Evaluation Across Five Benchmarks}",
        r"\label{tab:main_results}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
    ]

    for row in rows:
        vals = [str(row.get(c, "—")) for c in display_cols]
        lines.append(" & ".join(vals) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def save_csv(rows: list[dict], output_path: str) -> None:
    """Save Table 1 as CSV for import into spreadsheet/LaTeX."""
    display_cols = [
        "Dataset", "Pipeline", "N Docs", "N Queries",
        "Std Fail%", "Adv Fail%", "FCS",
        "CF%", "RG%", "CC%", "PH%", "Improvement%"
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=display_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict]) -> None:
    """Print Table 1 to terminal."""
    try:
        from tabulate import tabulate
        display = [
            {k: v for k, v in r.items()
             if k in ["Dataset", "Std Fail%", "Adv Fail%", "FCS",
                      "CF%", "RG%", "Improvement%"]}
            for r in rows
        ]
        print(tabulate(display, headers="keys", tablefmt="github"))
    except ImportError:
        for row in rows:
            print(
                f"  {row['Dataset']:<25} "
                f"Std={row['Std Fail%']}% "
                f"Adv={row['Adv Fail%']}% "
                f"FCS={row['FCS']} "
                f"Imp={row['Improvement%']}%"
            )


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate ProbeGuard experiment results into Table 1"
    )
    parser.add_argument(
        "--results-dir", default="experiments/results",
        help="Directory containing experiment result JSON files"
    )
    parser.add_argument(
        "--output-dir", default="experiments/results",
        help="Directory to write Table 1 files"
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    # Load
    results = load_results(args.results_dir)
    if not results:
        print(
            f"No result files found in '{args.results_dir}'. "
            "Run individual experiments first.",
            file=sys.stderr
        )
        return 1

    # Build table
    rows = build_table1(results)

    # Validate claims
    claims = validate_claims(rows)
    stats = compute_summary_stats(rows)

    # Print
    print(f"\n{'='*70}")
    print("ProbeGuard — Table 1: Benchmark Results")
    print(f"{'='*70}\n")
    print_table(rows)

    print(f"\n{'='*70}")
    print("Summary Statistics")
    print(f"{'='*70}")
    for k, v in stats.items():
        print(f"  {k:<40} {v}")

    print(f"\n{'='*70}")
    print("Paper Claim Validation")
    print(f"{'='*70}")
    all_pass = True
    for claim_id, result in claims.items():
        status = result["status"]
        icon = "✓" if result["passed"] else "✗"
        print(f"  [{icon}] {status:<5} {result['description']}")
        if not result["passed"]:
            all_pass = False

    # Save outputs
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Table 1 JSON
    table1_path = out_dir / "table1_summary.json"
    with open(table1_path, "w") as f:
        json.dump({
            "table1_rows": rows,
            "summary_stats": stats,
            "claim_validation": claims,
        }, f, indent=2)

    # Table 1 CSV
    csv_path = out_dir / "table1_summary.csv"
    save_csv(rows, str(csv_path))

    # LaTeX table
    latex_path = out_dir / "table1.tex"
    with open(latex_path, "w") as f:
        f.write(generate_latex_table(rows))

    print(f"\nOutputs saved:")
    print(f"  JSON : {table1_path}")
    print(f"  CSV  : {csv_path}")
    print(f"  LaTeX: {latex_path}")
    print()

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
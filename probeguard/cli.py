"""
ProbeGuard CLI

Commands:
  probeguard run      — Run full probe battery on a pipeline
  probeguard diagnose — Attribute a single query failure
  probeguard report   — Print a saved JSON report

Usage:
  probeguard run --corpus data/docs.jsonl --queries data/queries.txt \
                --pipeline-id my_rag_v1 --output reports/

  probeguard diagnose --query "What is the indemnification clause?" \
                      --expected "hold harmless" \
                      --corpus data/docs.jsonl

  probeguard report --path reports/my_rag_v1.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("probeguard.cli")


# ── Argument parser ───────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="probeguard",
        description="ProbeGuard — Adversarial RAG pipeline evaluation and attribution.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s 0.1.0"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable verbose logging"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # ── run ──────────────────────────────────────────────────────────────────
    run_p = subparsers.add_parser(
        "run",
        help="Run full ProbeGuard probe battery on a RAG pipeline.",
        description=(
            "Runs all four probes (chunk fracture, retrieval gap, "
            "corpus contradiction, prompt hijack), computes FCS, "
            "and runs RAGSurgeon attribution."
        ),
    )
    run_p.add_argument(
        "--corpus", "-c", required=True,
        help="Path to corpus file. Supported: .jsonl (id+text), .txt (one doc per line)"
    )
    run_p.add_argument(
        "--queries", "-q", required=True,
        help="Path to queries file. One query per line. "
             "Optional: 'query\\tanswer' for ground truth pairs."
    )
    run_p.add_argument(
        "--pipeline-id", default="pipeline",
        help="Human-readable pipeline identifier (used in reports)"
    )
    run_p.add_argument(
        "--output", "-o", default="reports/",
        help="Directory to write JSON report (default: reports/)"
    )
    run_p.add_argument(
        "--top-k", type=int, default=5,
        help="Retriever top-k (default: 5)"
    )
    run_p.add_argument(
        "--chunk-size", type=int, default=512,
        help="Chunk size in words (default: 512)"
    )
    run_p.add_argument(
        "--no-attribution", action="store_true",
        help="Skip RAGSurgeon attribution (faster)"
    )
    run_p.add_argument(
        "--llm-judge", action="store_true",
        help="Use Claude Haiku as LLM judge in prompt injection detector"
    )
    run_p.add_argument(
        "--force-rebuild", action="store_true",
        help="Force rebuild of probe indices"
    )

    # ── diagnose ─────────────────────────────────────────────────────────────
    diag_p = subparsers.add_parser(
        "diagnose",
        help="Attribute a single query failure using RAGSurgeon.",
        description=(
            "Runs all four RAGSurgeon detectors on one query and "
            "prints the full attribution report with fix recommendation."
        ),
    )
    diag_p.add_argument(
        "--query", required=True,
        help="The query to diagnose"
    )
    diag_p.add_argument(
        "--corpus", "-c", required=True,
        help="Path to corpus file"
    )
    diag_p.add_argument(
        "--expected", "-e", default=None,
        help="Expected answer (optional, improves attribution accuracy)"
    )
    diag_p.add_argument(
        "--output", "-o", default=None,
        help="Optional path to save JSON report"
    )
    diag_p.add_argument(
        "--llm-judge", action="store_true",
        help="Use Claude Haiku as LLM judge"
    )

    # ── report ───────────────────────────────────────────────────────────────
    rep_p = subparsers.add_parser(
        "report",
        help="Print a saved JSON report as a formatted CLI table.",
    )
    rep_p.add_argument(
        "--path", "-p", required=True,
        help="Path to saved ProbeGuard JSON report"
    )

    return parser


# ── Data loaders ──────────────────────────────────────────────────────────────

def _load_corpus(path: str) -> tuple[list[str], list[str]]:
    """
    Load corpus from file.
    Supports:
      .jsonl — each line: {"id": "...", "text": "..."}
      .txt   — one document per line, auto-generated IDs
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    documents, doc_ids = [], []

    if p.suffix == ".jsonl":
        with open(p) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                documents.append(obj.get("text", obj.get("content", "")))
                doc_ids.append(obj.get("id", f"doc_{i:06d}"))
    elif p.suffix == ".txt":
        with open(p) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if line:
                    documents.append(line)
                    doc_ids.append(f"doc_{i:06d}")
    elif p.suffix == ".json":
        with open(p) as f:
            data = json.load(f)
        if isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, dict):
                    documents.append(item.get("text", item.get("content", str(item))))
                    doc_ids.append(item.get("id", f"doc_{i:06d}"))
                else:
                    documents.append(str(item))
                    doc_ids.append(f"doc_{i:06d}")
    else:
        raise ValueError(
            f"Unsupported corpus format: {p.suffix}. Use .jsonl, .json, or .txt"
        )

    if not documents:
        raise ValueError(f"Corpus file is empty or could not be parsed: {path}")

    return documents, doc_ids


def _load_queries(path: str) -> tuple[list[str], list[tuple[str, str]]]:
    """
    Load queries from file.
    Supports:
      Plain lines:     one query per line
      TSV pairs:       query\\texpected_answer
    Returns (queries, qa_pairs).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Queries file not found: {path}")

    queries, qa_pairs = [], []
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "\t" in line:
                parts = line.split("\t", 1)
                queries.append(parts[0])
                qa_pairs.append((parts[0], parts[1]))
            else:
                queries.append(line)
                qa_pairs.append((line, ""))

    return queries, qa_pairs


# ── Command handlers ──────────────────────────────────────────────────────────

def _cmd_run(args: argparse.Namespace) -> int:
    """Handler for: probeguard run"""
    from probeguard.config import CONFIG
    from probeguard.base_pipeline import BaseRAGPipeline
    from probeguard.core import ProbeGuard
    from probeguard.report import format_batch_cli_report

    if args.verbose:
        logging.getLogger("probeguard").setLevel(logging.INFO)

    print(f"\nProbeGuard v0.1.0 — Run")
    print(f"  Pipeline ID : {args.pipeline_id}")
    print(f"  Corpus      : {args.corpus}")
    print(f"  Queries     : {args.queries}")
    print(f"  Output      : {args.output}\n")

    # Load data
    try:
        documents, doc_ids = _load_corpus(args.corpus)
        queries, qa_pairs = _load_queries(args.queries)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    print(f"  Loaded {len(documents)} docs, {len(queries)} queries.")

    # Override config
    CONFIG.default_top_k = args.top_k
    CONFIG.chunk_size = args.chunk_size

    # Build pipeline
    pipeline = BaseRAGPipeline(
        collection_name=f"probeguard_{args.pipeline_id}",
        top_k=args.top_k,
    )

    # Run ProbeGuard
    pg = ProbeGuard(
        pipeline=pipeline,
        pipeline_id=args.pipeline_id,
        use_llm_judge=args.llm_judge,
    )

    try:
        pg.ingest(documents, doc_ids)
        report = pg.evaluate(
            queries=queries,
            query_answer_pairs=qa_pairs,
            run_attribution=not args.no_attribution,
            force_rebuild=args.force_rebuild,
        )
    except Exception as e:
        print(f"\nProbeGuard run failed: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    # Print summary
    print("\n" + "=" * 60)
    print(report.summary())
    print("=" * 60)

    if not args.no_attribution and report.attribution_results:
        print(format_batch_cli_report(report.batch_report))

    # Save report
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{args.pipeline_id}_report.json"
    report.save(str(out_path))
    print(f"\nReport saved to: {out_path}")

    # Exit code: non-zero if FCS is dangerously high (>= 0.7)
    fcs = report.fcs_report.fcs_result.fcs
    if fcs >= 0.7:
        print(
            f"\nWarning: FCS={fcs:.2f} exceeds deployment safety threshold (0.7). "
            f"Exiting with code 1 — use this as a CI/CD gate."
        )
        return 1
    return 0


def _cmd_diagnose(args: argparse.Namespace) -> int:
    """Handler for: probeguard diagnose"""
    from probeguard.base_pipeline import BaseRAGPipeline
    from probeguard.core import ProbeGuard
    from probeguard.report import format_cli_report, save_json_report

    if args.verbose:
        logging.getLogger("probeguard").setLevel(logging.INFO)

    print(f"\nProbeGuard v0.1.0 — Diagnose")
    print(f"  Query    : {args.query}")
    print(f"  Expected : {args.expected or '(not provided)'}\n")

    try:
        documents, doc_ids = _load_corpus(args.corpus)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    pipeline = BaseRAGPipeline(collection_name="probeguard_diagnose_tmp")
    pg = ProbeGuard(
        pipeline=pipeline,
        pipeline_id="diagnose",
        use_llm_judge=args.llm_judge,
    )

    try:
        pg.ingest(documents, doc_ids)
        result = pg.diagnose(
            query=args.query,
            expected_answer=args.expected,
        )
    except Exception as e:
        print(f"\nDiagnose failed: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1

    # Print CLI report
    print(format_cli_report(result))

    # Save if requested
    if args.output:
        save_json_report(result, args.output)
        print(f"JSON report saved to: {args.output}")

    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    """Handler for: probeguard report"""
    p = Path(args.path)
    if not p.exists():
        print(f"Error: Report file not found: {args.path}", file=sys.stderr)
        return 1

    with open(p) as f:
        data = json.load(f)

    print(f"\nProbeGuard Report — {p.name}")
    print("=" * 60)
    print(f"  Pipeline ID  : {data.get('pipeline_id', 'unknown')}")
    print(f"  FCS          : {data.get('fcs', 'N/A')}")
    print(f"  Adversarial  : {data.get('adversarial_failure_rate', 'N/A')}")
    print(f"  Standard     : {data.get('standard_failure_rate', 'N/A')}")
    print()

    breakdown = data.get("probe_breakdown", {})
    if breakdown:
        print("  Probe breakdown:")
        for probe, stats in breakdown.items():
            rate = stats.get("rate", 0)
            print(f"    {probe:<30} {rate*100:.1f}%")
    print()

    rec = data.get("recommendation", "")
    if rec:
        print(f"  Recommendation: {rec}")
    print("=" * 60)
    return 0


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "run":
        return _cmd_run(args)
    elif args.command == "diagnose":
        return _cmd_diagnose(args)
    elif args.command == "report":
        return _cmd_report(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
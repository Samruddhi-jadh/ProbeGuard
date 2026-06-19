"""
Report — RAGSurgeon Phase 3

Formats AttributionResult into:
  1. Structured JSON (for programmatic use / API responses)
  2. CLI-ready human-readable report (for terminal output)
  3. Batch report (for multiple queries in one run)
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from probeguard.attributor import AttributionResult
from probeguard.fix_recommender import FixPriority

logger = logging.getLogger(__name__)

PRIORITY_SYMBOLS = {
    FixPriority.CRITICAL: "!!",
    FixPriority.HIGH:     " !",
    FixPriority.MEDIUM:   " ~",
    FixPriority.LOW:      "  ",
}

COMPONENT_LABELS = {
    "retriever": "Retriever",
    "chunker":   "Chunker",
    "corpus":    "Corpus",
    "prompt":    "Prompt template",
    "none":      "Unknown",
}


@dataclass
class BatchReport:
    pipeline_id: str
    total_queries: int
    attributed_queries: int
    attribution_rate: float
    component_breakdown: dict[str, int]
    priority_breakdown: dict[str, int]
    results: list[AttributionResult]
    generated_at: str


def format_cli_report(result: AttributionResult) -> str:
    """
    Format a single AttributionResult as a CLI report.
    Designed for human reading in a terminal.
    """
    sep = "─" * 60
    priority_sym = PRIORITY_SYMBOLS.get(result.fix.priority, "  ")
    comp_label = COMPONENT_LABELS.get(result.primary_component, result.primary_component)

    lines = [
        "",
        "╔══════════════════════════════════════════════════════════╗",
        "║             RAGSurgeon Attribution Report                ║",
        "╚══════════════════════════════════════════════════════════╝",
        "",
        f"  Query        : {result.query[:72]}",
        f"  Answer       : {result.pipeline_answer[:72]}",
        (f"  Expected     : {result.expected_answer[:72]}" if result.expected_answer else ""),
        "",
        sep,
        " ATTRIBUTION",
        sep,
        f"  Component    : {comp_label}",
        f"  Confidence   : {round(result.primary_confidence * 100)}%",
        f"  Summary      : {result.attribution_summary}",
        "",
        sep,
        " DETECTOR RESULTS",
        sep,
        f"  Retriever gap         : {'YES' if result.retriever_gap.is_retriever_gap else 'no '}"
        f"  (conf: {result.retriever_gap.confidence:.2f})",
        f"  Chunk fracture        : {'YES' if result.chunk_fracture.is_chunk_fracture else 'no '}"
        f"  (conf: {result.chunk_fracture.confidence:.2f})",
        f"  Corpus contradiction  : {'YES' if result.corpus_contradiction.is_corpus_contradiction else 'no '}"
        f"  (conf: {result.corpus_contradiction.confidence:.2f})",
        f"  Prompt injection      : {'YES' if result.prompt_injection.is_prompt_injection else 'no '}"
        f"  (conf: {result.prompt_injection.confidence:.2f})",
        "",
        sep,
        f" FIX RECOMMENDATION  [{priority_sym} {result.fix.priority.value}]",
        sep,
        f"  {result.fix.fix_title}",
        f"  Component    : {result.fix.component}",
        f"  Effort       : {result.fix.estimated_effort}",
        "",
        "  Steps:",
    ]

    for i, step in enumerate(result.fix.fix_steps, 1):
        lines.append(f"    {i}. {step}")

    lines += [
        "",
        "  Verification:",
    ]
    for step in result.fix.verification_steps:
        lines.append(f"    ✓ {step}")

    if result.fix.code_hint:
        lines += [
            "",
            "  Code hint:",
            *[f"    {line}" for line in result.fix.code_hint.split("\n")],
        ]

    lines += [
        "",
        sep,
        f"  Schema version: {result.schema_version}  |  "
        f"ProbeGuard version: {result.probeguard_version}",
        "",
    ]

    return "\n".join(filter(lambda x: x is not None, lines))


def save_json_report(
    result: AttributionResult,
    output_path: str,
) -> str:
    """Save attribution result as JSON. Returns written path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    logger.info(f"JSON report saved to {path}")
    return str(path)


def build_batch_report(
    results: list[AttributionResult],
    pipeline_id: str = "pipeline",
) -> BatchReport:
    """Build a batch summary report from multiple attribution results."""
    component_counts: dict[str, int] = {}
    priority_counts: dict[str, int] = {}
    attributed = 0

    for r in results:
        comp = r.primary_component
        component_counts[comp] = component_counts.get(comp, 0) + 1
        if comp != "none":
            attributed += 1
        priority_counts[r.fix.priority.value] = (
            priority_counts.get(r.fix.priority.value, 0) + 1
        )

    return BatchReport(
        pipeline_id=pipeline_id,
        total_queries=len(results),
        attributed_queries=attributed,
        attribution_rate=round(attributed / len(results), 4) if results else 0.0,
        component_breakdown=component_counts,
        priority_breakdown=priority_counts,
        results=results,
        generated_at=datetime.utcnow().isoformat() + "Z",
    )


def format_batch_cli_report(batch: BatchReport) -> str:
    """Format batch report as CLI summary table."""
    sep = "─" * 60
    lines = [
        "",
        "╔══════════════════════════════════════════════════════════╗",
        "║           RAGSurgeon Batch Attribution Report            ║",
        "╚══════════════════════════════════════════════════════════╝",
        "",
        f"  Pipeline     : {batch.pipeline_id}",
        f"  Generated    : {batch.generated_at}",
        f"  Total queries: {batch.total_queries}",
        f"  Attributed   : {batch.attributed_queries} ({batch.attribution_rate*100:.1f}%)",
        "",
        sep,
        " COMPONENT BREAKDOWN",
        sep,
    ]

    for comp, count in sorted(batch.component_breakdown.items(), key=lambda x: -x[1]):
        label = COMPONENT_LABELS.get(comp, comp)
        bar = "█" * count
        lines.append(f"  {label:<20} {bar} {count}")

    lines += [
        "",
        sep,
        " PRIORITY BREAKDOWN",
        sep,
    ]

    for priority in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        count = batch.priority_breakdown.get(priority, 0)
        sym = PRIORITY_SYMBOLS.get(FixPriority(priority), "  ")
        lines.append(f"  [{sym} {priority}]  {count} queries")

    lines += ["", sep, ""]
    return "\n".join(lines)
"""
ProbeGuard — Adversarial Stress Testing and Root Cause Attribution
for Production RAG Pipelines.

Public API:
    from probeguard import ProbeGuard
    from probeguard import Attributor
    from probeguard import FCSCalculator
    from probeguard.integrations import LangChainProbeGuard, LlamaIndexProbeGuard

Quickstart:
    from probeguard import ProbeGuard
    from probeguard.base_pipeline import BaseRAGPipeline

    pipeline = BaseRAGPipeline(collection_name="my_docs")
    pg = ProbeGuard(pipeline)
    pg.ingest(documents, doc_ids)
    report = pg.evaluate(queries)
    print(report.summary())
"""

import logging
import os 

from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY", "False")
from probeguard.config import CONFIG, ProbeGuardConfig
from probeguard.base_pipeline import BaseRAGPipeline, PipelineResponse
from probeguard.attributor import Attributor, AttributionResult
from probeguard.fcs_metric import FCSCalculator, FCSResult, StandardEvalResult
from probeguard.report import (
    format_cli_report,
    format_batch_cli_report,
    save_json_report,
    build_batch_report,
)
from probeguard.core import ProbeGuard

__version__ = "0.1.0"
__author__  = "ProbeGuard Contributors"
__all__ = [
    "ProbeGuard",
    "Attributor",
    "FCSCalculator",
    "StandardEvalResult",
    "BaseRAGPipeline",
    "CONFIG",
    "ProbeGuardConfig",
    "__version__",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())
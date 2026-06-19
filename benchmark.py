"""
ProbeGuard Competitive Benchmark
=================================
Evaluates your ProductionRAGPipeline using ProbeGuard's full suite:
  - Chunk Fracture probe
  - Retrieval Gap probe
  - Corpus Contradiction probe
  - Prompt Hijack probe
  - FCS (Failure Coverage Score)

Then benchmarks retrieval quality against LlamaIndex, LangChain, Haystack.
"""

import time
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

# ── Your pipeline ──────────────────────────────────────────────────────────────
from rag import ProductionRAGPipeline
from probeguard import ProbeGuard
from probeguard.base_pipeline import BaseRAGPipeline, PipelineResponse

# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

DOCS = [
    "Value at Risk (VaR) is the maximum potential loss at a given confidence level over a time horizon.",
    "MiFID II regulates financial markets in the EU and mandates trade reporting and transparency.",
    "A repo agreement involves borrowing cash by using securities as collateral with a repurchase promise.",
    "Basel III sets minimum capital requirements for banks to ensure financial stability.",
    "LIBOR is a benchmark interest rate at which major global banks lend to one another.",
    "Credit Default Swap (CDS) is a financial derivative that transfers credit risk between parties.",
    "Quantitative easing is a monetary policy where central banks buy securities to inject liquidity.",
    "Margin call occurs when account equity falls below the broker's required minimum balance.",
]

IDS = [str(i) for i in range(len(DOCS))]

# (query, ground_truth_keyword)
EVAL_DATA = [
    ("What is Value at Risk?",          "maximum potential loss"),
    ("What does MiFID II regulate?",    "trade reporting"),
    ("What is a repo agreement?",       "borrow cash"),
    ("What does Basel III require?",    "capital requirements"),
    ("What is LIBOR?",                  "benchmark interest rate"),
    ("What is a Credit Default Swap?",  "credit risk"),
    ("What is quantitative easing?",    "inject liquidity"),
    ("What triggers a margin call?",    "minimum balance"),
]

QUERIES    = [q for q, _ in EVAL_DATA]
QA_PAIRS   = list(EVAL_DATA)


# ──────────────────────────────────────────────────────────────────────────────
# ProbeGuard-compatible wrapper for ProductionRAGPipeline
# ProbeGuard expects BaseRAGPipeline interface:
#   .ingest(docs, ids, metadatas)
#   .run(query) → PipelineResponse
#   .collection  (ChromaDB collection)
# ──────────────────────────────────────────────────────────────────────────────

class ProductionRAGWrapper(BaseRAGPipeline):
    """
    Wraps your ProductionRAGPipeline so ProbeGuard can drive it.
    BaseRAGPipeline expects:
      - ingest(docs, ids, metadatas=None)
      - run(query) -> PipelineResponse
      - self.collection  (ChromaDB collection object)
    """

    def __init__(self):
        self._inner = ProductionRAGPipeline(
            collection_name="pg_bench",
            persist_directory=".chroma_pg_bench"
        )
        # Expose collection for ProbeGuard's contradiction/hijack probes
        self.collection = self._inner.collection

    def ingest(
        self,
        documents: list[str],
        doc_ids: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> None:
        self._inner.ingest(documents, doc_ids)

    def run(self, query: str) -> PipelineResponse:
        result = self._inner.run(query)
        return PipelineResponse(
            query=query,
            answer=result["answer"],
            retrieved_docs=result["context"],
            doc_ids=[str(i) for i in range(len(result["context"]))],
            retrieval_scores=[1.0] * len(result["context"]),
            metadata={"source": "ProductionRAGPipeline"},
        )


# ──────────────────────────────────────────────────────────────────────────────
# Step 1 — ProbeGuard Full Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def run_probeguard_evaluation() -> dict:
    print("\n" + "="*60)
    print("  🔍  ProbeGuard Full Evaluation")
    print("="*60)

    wrapper = ProductionRAGWrapper()
    pg = ProbeGuard(
        pipeline=wrapper,
        pipeline_id="ProductionRAGPipeline",
        persist_dir=".probeguard_cache",
        use_llm_judge=False,   # set True if ANTHROPIC_API_KEY is set
    )

    # ✅ Single ingest — goes into both pipeline AND probe indices
    pg.ingest(DOCS, IDS)

    print("  Running adversarial probes (chunk fracture, retrieval gap,")
    print("  corpus contradiction, prompt hijack)...")

    report = pg.evaluate(
        queries=QUERIES,
        query_answer_pairs=QA_PAIRS,
        run_attribution=True,
    )

    print("\n" + report.summary())

    # Save JSON report
    out = report.save("reports/probeguard_report.json")
    print(f"\n  📄 Full report saved → {out}")

    return report.to_dict()


# ──────────────────────────────────────────────────────────────────────────────
# Step 2 — Retrieval Benchmark (vs competitors)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    name: str
    retrieval_accuracy: float
    answer_relevance: float
    avg_latency_ms: float
    p95_latency_ms: float
    errors: int
    raw: List[Dict] = field(default_factory=list)

    def display(self):
        bar = "█" * int(self.retrieval_accuracy * 20)
        print(f"\n{'='*60}")
        print(f"  {self.name}")
        print(f"{'='*60}")
        print(f"  Retrieval Accuracy : {bar:<20} {self.retrieval_accuracy*100:.1f}%")
        print(f"  Answer Relevance   : {self.answer_relevance*100:.1f}%")
        print(f"  Avg Latency        : {self.avg_latency_ms:.1f} ms")
        print(f"  P95 Latency        : {self.p95_latency_ms:.1f} ms")
        print(f"  Errors             : {self.errors}")


class RAGAdapter:
    name: str = "Base"
    available: bool = True

    def ingest(self, docs: List[str], ids: List[str]): ...
    def query(self, question: str) -> Dict[str, Any]: ...


# ── Your Pipeline ──────────────────────────────────────────────────────────────

class ProductionRAGAdapter(RAGAdapter):
    name = "⭐ ProductionRAGPipeline (Yours)"

    def __init__(self):
        self._pipeline = ProductionRAGPipeline(
            collection_name="bench_prod",
            persist_directory=".chroma_bench_prod"
        )

    def ingest(self, docs, ids):
        self._pipeline.ingest(docs, ids)

    def query(self, question):
        r = self._pipeline.run(question)
        return {"context": r["context"], "answer": r["answer"]}


# ── LlamaIndex ─────────────────────────────────────────────────────────────────

class LlamaIndexAdapter(RAGAdapter):
    name = "LlamaIndex (VectorStoreIndex)"

    def __init__(self):
        self.index = None
        try:
            from llama_index.core import VectorStoreIndex, Document
            self._VectorStoreIndex = VectorStoreIndex
            self._Document = Document
            self.available = True
        except ImportError:
            self.available = False
            print("  [SKIP] LlamaIndex: pip install llama-index-core")

    def ingest(self, docs, ids):
        if not self.available: return
        documents = [self._Document(text=d, doc_id=i) for d, i in zip(docs, ids)]
        self.index = self._VectorStoreIndex.from_documents(documents)

    def query(self, question):
        if not self.available or not self.index:
            return {"context": [], "answer": ""}
        engine = self.index.as_query_engine(similarity_top_k=3)
        resp = engine.query(question)
        ctx = [n.text for n in resp.source_nodes] if hasattr(resp, "source_nodes") else []
        return {"context": ctx, "answer": str(resp)}


# ── LangChain ──────────────────────────────────────────────────────────────────

class LangChainAdapter(RAGAdapter):
    name = "LangChain (Chroma + BGE)"

    def __init__(self):
        self.retriever = None
        try:
            from langchain_community.vectorstores import Chroma
            from langchain_huggingface import HuggingFaceEmbeddings
            self._Chroma = Chroma
            self._Embeddings = HuggingFaceEmbeddings
            self.available = True
        except ImportError:
            self.available = False
            print("  [SKIP] LangChain: pip install langchain-community langchain-huggingface")

    def ingest(self, docs, ids):
        if not self.available: return
        emb = self._Embeddings(model_name="BAAI/bge-small-en-v1.5")
        vs = self._Chroma.from_texts(docs, embedding=emb, ids=ids,
                                     collection_name="bench_lc")
        self.retriever = vs.as_retriever(search_kwargs={"k": 3})

    def query(self, question):
        if not self.available or not self.retriever:
            return {"context": [], "answer": ""}
        results = self.retriever.invoke(question)
        ctx = [r.page_content for r in results]
        return {"context": ctx, "answer": ctx[0][:150] if ctx else ""}


# ── Haystack ───────────────────────────────────────────────────────────────────

class HaystackAdapter(RAGAdapter):
    name = "Haystack (InMemoryBM25)"

    def __init__(self):
        self.store = None
        try:
            from haystack.document_stores.in_memory import InMemoryDocumentStore
            from haystack.components.retrievers.in_memory import InMemoryBM25Retriever
            from haystack.dataclasses import Document
            self._Store = InMemoryDocumentStore
            self._Retriever = InMemoryBM25Retriever
            self._Document = Document
            self.available = True
        except ImportError:
            self.available = False
            print("  [SKIP] Haystack: pip install haystack-ai")

    def ingest(self, docs, ids):
        if not self.available: return
        self.store = self._Store()
        self.store.write_documents(
            [self._Document(content=d, id=i) for d, i in zip(docs, ids)]
        )

    def query(self, question):
        if not self.available or not self.store:
            return {"context": [], "answer": ""}
        ret = self._Retriever(document_store=self.store)
        results = ret.run(query=question, top_k=3)
        ctx = [d.content for d in results["documents"]]
        return {"context": ctx, "answer": ctx[0][:150] if ctx else ""}


# ── Benchmarker ────────────────────────────────────────────────────────────────

class RAGBenchmark:

    def __init__(self, eval_data):
        self.eval_data = eval_data

    def _hit(self, texts, keyword):
        return keyword.lower() in " ".join(texts).lower()

    def run(self, adapter: RAGAdapter) -> BenchmarkResult:
        print(f"\n  ⏳ {adapter.name}")
        latencies, r_hits, a_hits, errors, raw = [], 0, 0, 0, []

        for query, keyword in self.eval_data:
            try:
                t0 = time.perf_counter()
                result = adapter.query(query)
                ms = (time.perf_counter() - t0) * 1000

                latencies.append(ms)
                r = self._hit(result["context"], keyword)
                a = keyword.lower() in result["answer"].lower()
                r_hits += int(r)
                a_hits += int(a)
                raw.append({"query": query, "keyword": keyword,
                            "r_hit": r, "a_hit": a, "latency": ms})

            except Exception as e:
                errors += 1
                latencies.append(0)
                print(f"    ✗ Error: {e}")

        n = len(self.eval_data)
        return BenchmarkResult(
            name=adapter.name,
            retrieval_accuracy=r_hits / n,
            answer_relevance=a_hits / n,
            avg_latency_ms=float(np.mean(latencies)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            errors=errors,
            raw=raw,
        )

    def leaderboard(self, results: List[BenchmarkResult]):
        print("\n\n" + "="*60)
        print("  🏆  RETRIEVAL LEADERBOARD")
        print("="*60)
        ranked = sorted(results, key=lambda r: r.retrieval_accuracy, reverse=True)
        medals = ["🥇", "🥈", "🥉"]
        for i, r in enumerate(ranked):
            medal = medals[i] if i < 3 else f"#{i+1}"
            print(f"  {medal}  {r.name:<42} {r.retrieval_accuracy*100:.1f}%  |  {r.avg_latency_ms:.0f}ms")
        print("="*60)


# ──────────────────────────────────────────────────────────────────────────────
# Combined Summary
# ──────────────────────────────────────────────────────────────────────────────

def print_combined_summary(pg_dict: dict, bench_results: List[BenchmarkResult]):
    print("\n\n" + "="*60)
    print("  📊  COMBINED SUMMARY")
    print("="*60)
    print(f"\n  ProbeGuard FCS Score       : {pg_dict['fcs']:.2f}")
    print(f"  Adversarial Failure Rate   : {pg_dict['adversarial_failure_rate']*100:.1f}%")
    print(f"  Standard Failure Rate      : {pg_dict['standard_failure_rate']*100:.1f}%")
    print(f"\n  Probe Breakdown:")
    for probe, data in pg_dict["probe_breakdown"].items():
        print(f"    {probe:<30} {data['rate']*100:.0f}% failure rate")

    print(f"\n  Retrieval Accuracy vs Competitors:")
    for r in sorted(bench_results, key=lambda x: x.retrieval_accuracy, reverse=True):
        bar = "█" * int(r.retrieval_accuracy * 20)
        print(f"    {r.name:<42} {bar:<20} {r.retrieval_accuracy*100:.1f}%")
    print("="*60)
    print(f"\n  Recommendation: {pg_dict['recommendation']}")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("🚀  ProbeGuard + Competitive RAG Benchmark")
    print("="*60)

    # 1. ProbeGuard full adversarial evaluation on YOUR pipeline
    pg_dict = run_probeguard_evaluation()

    # 2. Retrieval benchmark vs competitors
    print("\n\n" + "="*60)
    print("  📦  Retrieval Benchmark vs Competitors")
    print("="*60)

    adapters = [
        ProductionRAGAdapter(),
        LlamaIndexAdapter(),
        LangChainAdapter(),
        HaystackAdapter(),
    ]

    print("\n  📥 Ingesting documents...")
    for adapter in adapters:
        if adapter.available:
            try:
                adapter.ingest(DOCS, IDS)
                print(f"  ✓ {adapter.name}")
            except Exception as e:
                print(f"  ✗ {adapter.name}: {e}")
                adapter.available = False

    bench = RAGBenchmark(EVAL_DATA)
    results = []

    print("\n  🔎 Running queries...")
    for adapter in adapters:
        if adapter.available:
            r = bench.run(adapter)
            r.display()
            results.append(r)

    bench.leaderboard(results)

    # 3. Combined summary
    print_combined_summary(pg_dict, results)
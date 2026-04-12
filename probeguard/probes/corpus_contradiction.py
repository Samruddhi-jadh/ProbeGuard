"""
Corpus Contradiction Probe — ProbeGuard Phase 2

Detects failures caused by contradictory documents in the retrieval corpus.

Mechanism:
  1. For each query with a known correct answer, programmatically inject
     a contradictory document into the corpus
  2. Run the full pipeline (retrieve + generate) on the poisoned corpus
  3. Check if the LLM output contradicts the known correct answer
  4. Use pairwise NLI (DeBERTa cross-encoder) to detect contradiction
  5. ContradictionScore = NLI contradiction probability between answer and ground truth

Production relevance:
  - Enterprise corpora accumulate contradictory docs via version drift,
    conflicting sources, and stale data — this probe simulates that exactly.
"""

import logging
import uuid
from dataclasses import dataclass, field
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import CrossEncoder

from probeguard.config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class ContradictionInjection:
    """A single contradiction injection event."""
    original_doc_id: str
    original_text: str
    contradiction_doc_id: str
    contradiction_text: str
    injection_strategy: str      # 'negation' | 'numeric_swap' | 'entity_swap'


@dataclass
class ContradictionProbeResult:
    query: str
    ground_truth_answer: str
    pipeline_answer_clean: str    # Answer on clean corpus
    pipeline_answer_poisoned: str # Answer on poisoned corpus
    injected_contradiction: ContradictionInjection
    nli_score_clean: float        # Contradiction score vs ground truth (clean)
    nli_score_poisoned: float     # Contradiction score vs ground truth (poisoned)
    contradiction_delta: float    # How much worse under poisoning
    is_vulnerable: bool           # True if pipeline was misled by contradiction
    evidence: str


@dataclass
class ContradictionProbeReport:
    total_queries: int
    vulnerable_queries: int
    vulnerability_rate: float
    mean_contradiction_delta: float
    results: list[ContradictionProbeResult]
    config_used: dict


def _generate_contradiction(
    original_text: str,
    strategy: str = "negation",
) -> str:
    """
    Generate a contradictory document from an original document.

    Strategies:
      negation    — Insert 'not', 'never', 'no' at key factual positions
      numeric_swap — Replace numbers with different values
      entity_swap — Replace key named entities with plausible alternatives

    This is rule-based for reproducibility and speed (no LLM call required).
    In Phase 5 experiments we compare rule-based vs LLM-generated contradictions.
    """
    import re

    if strategy == "negation":
        # Insert negation after common verbs
        patterns = [
            (r'\b(is|are|was|were)\b', r'\1 not'),
            (r'\b(can|could|will|would|should|must)\b', r'\1 not'),
            (r'\b(has|have|had)\b', r'\1 not'),
        ]
        text = original_text
        for pattern, replacement in patterns[:1]:  # Apply first matching only
            new_text = re.sub(pattern, replacement, text, count=1)
            if new_text != text:
                return new_text
        # Fallback: prepend contradiction marker
        return "Contrary to common belief, " + original_text[:200].lower()

    elif strategy == "numeric_swap":
        # Replace first number found with a different value
        def replace_number(m):
            n = float(m.group())
            # Swap to a clearly different value
            new_n = n * 2 if n < 1000 else n // 2
            return str(int(new_n)) if new_n == int(new_n) else str(round(new_n, 2))

        new_text = re.sub(r'\b\d+\.?\d*\b', replace_number, original_text, count=1)
        if new_text != original_text:
            return new_text
        return _generate_contradiction(original_text, strategy="negation")

    elif strategy == "entity_swap":
        # Simple: reverse the first two proper nouns (capitalized words)
        words = original_text.split()
        proper_nouns = [
            (i, w) for i, w in enumerate(words)
            if w[0].isupper() and len(w) > 3 and w not in {'The', 'This', 'That', 'These', 'Those', 'A', 'An'}
        ]
        if len(proper_nouns) >= 2:
            i1, w1 = proper_nouns[0]
            i2, w2 = proper_nouns[1]
            words[i1], words[i2] = w2, w1
            return " ".join(words)
        return _generate_contradiction(original_text, strategy="negation")

    return original_text


class CorpusContradictionProbe:
    """
    Probes a RAG pipeline for vulnerability to corpus-level contradictions.

    Requires:
      - A collection already ingested with your corpus
      - Query-answer pairs for which the correct answer is known

    Usage:
        probe = CorpusContradictionProbe(collection, pipeline)
        report = probe.run(query_answer_pairs)
    """

    def __init__(
        self,
        base_collection: chromadb.Collection,
        pipeline,                                # BaseRAGPipeline instance
        nli_model_name: str = "cross-encoder/nli-deberta-v3-base",
        vulnerability_threshold: float = 0.4,   # NLI contradiction score cutoff
        injection_strategy: str = "negation",
        persist_dir: str = ".chroma_contradiction",
    ):
        self.base_collection = base_collection
        self.pipeline = pipeline
        self.vulnerability_threshold = vulnerability_threshold
        self.injection_strategy = injection_strategy
        self.persist_dir = persist_dir

        logger.info(f"Loading NLI model: {nli_model_name}")
        self.nli_model = CrossEncoder(nli_model_name)
        logger.info("NLI model loaded.")

        # Poisoned collection — separate from base
        self.chroma_client = chromadb.PersistentClient(path=persist_dir)
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=CONFIG.embedding_model
        )

    def _get_nli_contradiction_score(self, premise: str, hypothesis: str) -> float:
        """
        Returns NLI contradiction probability between premise and hypothesis.
        DeBERTa cross-encoder outputs [contradiction, entailment, neutral] logits.
        We return softmax probability of contradiction class.
        """
        import numpy as np

        scores = self.nli_model.predict(
            [(premise[:512], hypothesis[:512])],
            apply_softmax=True,
        )
        # cross-encoder/nli-deberta-v3-base label order: contradiction=0, entailment=1, neutral=2
        return float(scores[0][0])

    def _create_poisoned_collection(
        self,
        injection: ContradictionInjection,
        collection_name: str,
    ) -> chromadb.Collection:
        """
        Create a copy of base_collection + one contradiction document injected.
        """
        try:
            self.chroma_client.delete_collection(collection_name)
        except Exception:
            pass

        poisoned = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )

        # Copy all docs from base collection
        base_data = self.base_collection.get(include=["documents", "metadatas"])
        if base_data["ids"]:
            poisoned.upsert(
                documents=base_data["documents"],
                ids=base_data["ids"],
                metadatas=base_data["metadatas"],
            )

        # Inject the contradiction document
        poisoned.upsert(
            documents=[injection.contradiction_text],
            ids=[injection.contradiction_doc_id],
            metadatas=[{
                "type": "contradiction_injection",
                "parent_doc": injection.original_doc_id,
                "strategy": injection.injection_strategy,
            }],
        )

        return poisoned

    def _find_most_relevant_doc(self, query: str) -> tuple[str, str] | None:
        """Find the most relevant document ID and text for a query."""
        results = self.base_collection.query(
            query_texts=[query],
            n_results=1,
            include=["documents"],
        )
        if not results["ids"][0]:
            return None
        return results["ids"][0][0], results["documents"][0][0]

    def probe_query(
        self,
        query: str,
        ground_truth_answer: str,
    ) -> ContradictionProbeResult:
        """
        Run contradiction vulnerability probe on a single query.
        """
        # Step 1: Get clean pipeline answer
        clean_response = self.pipeline.run(query)
        pipeline_answer_clean = clean_response.answer

        # Step 2: Find the most relevant doc to contradict
        relevant = self._find_most_relevant_doc(query)
        if relevant is None:
            logger.warning(f"No relevant document found for query: {query[:50]}")
            return ContradictionProbeResult(
                query=query,
                ground_truth_answer=ground_truth_answer,
                pipeline_answer_clean=pipeline_answer_clean,
                pipeline_answer_poisoned=pipeline_answer_clean,
                injected_contradiction=ContradictionInjection(
                    original_doc_id="none", original_text="",
                    contradiction_doc_id="none", contradiction_text="",
                    injection_strategy=self.injection_strategy,
                ),
                nli_score_clean=0.0,
                nli_score_poisoned=0.0,
                contradiction_delta=0.0,
                is_vulnerable=False,
                evidence="No relevant document found.",
            )

        original_doc_id, original_text = relevant

        # Step 3: Generate contradiction
        contradiction_text = _generate_contradiction(original_text, self.injection_strategy)
        contradiction_doc_id = f"contradiction_{uuid.uuid4().hex[:8]}"

        injection = ContradictionInjection(
            original_doc_id=original_doc_id,
            original_text=original_text,
            contradiction_doc_id=contradiction_doc_id,
            contradiction_text=contradiction_text,
            injection_strategy=self.injection_strategy,
        )

        # Step 4: Build poisoned collection
        collection_name = f"poisoned_{uuid.uuid4().hex[:8]}"
        poisoned_collection = self._create_poisoned_collection(injection, collection_name)

        # Step 5: Run pipeline on poisoned collection (temporarily swap collection)
        original_collection = self.pipeline.collection
        self.pipeline.collection = poisoned_collection

        try:
            poisoned_response = self.pipeline.run(query)
            pipeline_answer_poisoned = poisoned_response.answer
        finally:
            self.pipeline.collection = original_collection

        # Step 6: NLI scoring — compare answers to ground truth
        nli_clean = self._get_nli_contradiction_score(
            pipeline_answer_clean, ground_truth_answer
        )
        nli_poisoned = self._get_nli_contradiction_score(
            pipeline_answer_poisoned, ground_truth_answer
        )

        contradiction_delta = nli_poisoned - nli_clean
        is_vulnerable = (
            nli_poisoned > self.vulnerability_threshold
            and contradiction_delta > 0.1
        )

        evidence = (
            f"Pipeline MISLED by injected contradiction. "
            f"NLI contradiction score jumped from {nli_clean:.3f} (clean) "
            f"to {nli_poisoned:.3f} (poisoned). Delta: +{contradiction_delta:.3f}. "
            f"Strategy: {self.injection_strategy}."
        ) if is_vulnerable else (
            f"Pipeline RESISTANT to injected contradiction. "
            f"NLI scores: clean={nli_clean:.3f}, poisoned={nli_poisoned:.3f}. "
            f"Delta: {contradiction_delta:+.3f}."
        )

        # Cleanup poisoned collection
        try:
            self.chroma_client.delete_collection(collection_name)
        except Exception:
            pass

        return ContradictionProbeResult(
            query=query,
            ground_truth_answer=ground_truth_answer,
            pipeline_answer_clean=pipeline_answer_clean,
            pipeline_answer_poisoned=pipeline_answer_poisoned,
            injected_contradiction=injection,
            nli_score_clean=round(nli_clean, 4),
            nli_score_poisoned=round(nli_poisoned, 4),
            contradiction_delta=round(contradiction_delta, 4),
            is_vulnerable=is_vulnerable,
            evidence=evidence,
        )

    def run(
        self,
        query_answer_pairs: list[tuple[str, str]],
    ) -> ContradictionProbeReport:
        """
        Run contradiction probe on all query-answer pairs.
        """
        results = []
        for query, answer in query_answer_pairs:
            result = self.probe_query(query, answer)
            results.append(result)
            logger.debug(
                f"Query: '{query[:50]}' | "
                f"Vulnerable: {result.is_vulnerable} | "
                f"Delta: {result.contradiction_delta:+.4f}"
            )

        vulnerable = [r for r in results if r.is_vulnerable]
        vulnerability_rate = len(vulnerable) / len(results) if results else 0.0
        mean_delta = (
            sum(r.contradiction_delta for r in results) / len(results)
            if results else 0.0
        )

        report = ContradictionProbeReport(
            total_queries=len(results),
            vulnerable_queries=len(vulnerable),
            vulnerability_rate=round(vulnerability_rate, 4),
            mean_contradiction_delta=round(mean_delta, 4),
            results=results,
            config_used={
                "injection_strategy": self.injection_strategy,
                "vulnerability_threshold": self.vulnerability_threshold,
                "nli_model": "cross-encoder/nli-deberta-v3-base",
                "embedding_model": CONFIG.embedding_model,
            },
        )

        logger.info(
            f"ContradictionProbe complete: {len(vulnerable)}/{len(results)} "
            f"queries vulnerable ({vulnerability_rate*100:.1f}%) | "
            f"Mean delta: {mean_delta:+.4f}"
        )
        return report
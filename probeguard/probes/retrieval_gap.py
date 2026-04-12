"""
Retrieval Gap Probe — ProbeGuard Phase 1 (v2)

Detects failures where the retriever fails to find relevant documents
when the query is phrased differently (synonyms, jargon, paraphrasing).

Mechanism:
  1. Take a query
  2. Generate N paraphrases using lexical + template strategies
     (NO ChromaDB queries during paraphrase generation — fixes dim mismatch)
  3. Run each paraphrase through the retriever via query_texts
  4. Measure rank degradation vs original query
  5. GapScore = mean rank delta across paraphrases, normalised to [0, 1]

v2 fixes:
    CRITICAL — dimension mismatch eliminated:
        v1 called self.collection.query(query_embeddings=[paraphrase_emb])
        where paraphrase_emb is 384-dim (MiniLM) but collection is 768-dim (BGE).
        Fix: paraphrase generation never touches ChromaDB.
        Retrieval uses query_texts= so ChromaDB applies its own embedding function
        (BGE, 768-dim) — always matches the collection.

    Paraphrase quality improved:
        v1 used corpus sentences as "paraphrase proxies" — these are not
        paraphrases of the query, they are retrieval results. RG% was measuring
        corpus coverage not retrieval stability.
        Fix: rule-based lexical rewrites + template expansion produce real
        semantic variants of the query without any model dependency.
"""

import logging
import re
from dataclasses import dataclass

import numpy as np

import chromadb

from probeguard.config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class RetrievalGapResult:
    original_query:     str
    paraphrases:        list[str]
    original_top_ids:   list[str]
    paraphrase_top_ids: list[list[str]]
    rank_deltas:        list[float]
    gap_score:          float
    is_gap:             bool
    missed_on_paraphrase: list[str]
    evidence:           str


@dataclass
class RetrievalGapReport:
    total_queries:  int
    gap_queries:    int
    gap_rate:       float
    mean_gap_score: float
    results:        list[RetrievalGapResult]
    config_used:    dict


# ── Paraphrase templates ───────────────────────────────────────────────────────
# Rule-based rewrites that produce real semantic variants without any model.
# Each template captures a different retrieval surface: question form,
# declarative form, interrogative prefix, nominalisation, etc.

_STOPWORDS = {"a", "an", "the", "is", "are", "was", "were", "be", "been",
              "being", "have", "has", "had", "do", "does", "did", "will",
              "would", "could", "should", "may", "might", "shall", "can",
              "of", "in", "on", "at", "to", "for", "with", "by", "from",
              "up", "about", "into", "through", "during", "before", "after"}

_QW = {"what", "who", "where", "when", "why", "how", "which", "whom", "whose"}


def _strip_question_mark(q: str) -> str:
    return q.rstrip("?").strip()


def _drop_question_word(q: str) -> str:
    """'What is the capital of France?' → 'the capital of France'"""
    tokens = q.split()
    if tokens and tokens[0].lower() in _QW:
        tokens = tokens[1:]
    if tokens and tokens[0].lower() in {"is", "are", "was", "were", "did",
                                         "does", "do", "has", "have"}:
        tokens = tokens[1:]
    return " ".join(tokens).rstrip("?").strip()


def _key_terms(q: str) -> str:
    """Extract content words, drop stopwords and question words."""
    tokens = re.findall(r'\b\w+\b', q.lower())
    return " ".join(t for t in tokens if t not in _STOPWORDS and t not in _QW)


def generate_paraphrases(query: str, n: int = 5) -> list[str]:
    """
    Generate up to n lexical paraphrases of query.

    Strategy: apply a priority-ordered list of rewrite templates.
    Each template targets a different retrieval surface that real users
    might use for the same information need.

    No model, no ChromaDB, no embedding — pure string operations.
    Always produces at least 3 variants even for very short queries.
    """
    q     = query.strip()
    base  = _strip_question_mark(q)
    core  = _drop_question_word(q)
    terms = _key_terms(q)

    candidates = []

    # Template 1: declarative nominalisation
    # "What is the capital of France?" → "the capital of France"
    if core and core.lower() != base.lower():
        candidates.append(core)

    # Template 2: "Tell me about X"
    if core:
        candidates.append(f"Tell me about {core.lower()}")

    # Template 3: "Explain X"
    if core:
        candidates.append(f"Explain {core.lower()}")

    # Template 4: keyword extraction (simulates jargon/sparse query)
    if terms and terms.lower() not in [c.lower() for c in candidates]:
        candidates.append(terms)

    # Template 5: "Provide information on X"
    if core:
        candidates.append(f"Provide information on {core.lower()}")

    # Template 6: "What do you know about X"
    if core:
        candidates.append(f"What do you know about {core.lower()}")

    # Template 7: slight lexical swap — question word variants
    q_lower = q.lower()
    if q_lower.startswith("what"):
        candidates.append("which" + q[4:])
    elif q_lower.startswith("who"):
        candidates.append("which person" + q[3:])
    elif q_lower.startswith("how"):
        candidates.append("in what way" + q[3:])

    # Template 8: passive-ish reframe
    candidates.append(f"Background on {core.lower()}" if core else base)

    # Template 9: append "information" for sparse-query simulation
    candidates.append(f"{terms} information" if terms else base)

    # Deduplicate, remove empties, remove exact match to original
    seen  = {q.lower(), base.lower()}
    final = []
    for c in candidates:
        c = c.strip()
        if c and c.lower() not in seen and len(c) > 3:
            seen.add(c.lower())
            final.append(c)
        if len(final) >= n:
            break

    # Hard fallback: if somehow we got nothing, use base form
    if not final:
        final = [base, f"Tell me about {base.lower()}", terms or base]

    return final[:n]


class RetrievalGapProbe:
    """
    Probes a RAG pipeline for retrieval gap failures.

    The probe ONLY uses query_texts= when calling ChromaDB — never
    query_embeddings= — so the collection's own embedding function
    (BGE, 768-dim) always handles encoding. No dimension mismatch possible.

    Usage:
        probe = RetrievalGapProbe(collection)
        report = probe.run(queries)
    """

    def __init__(
        self,
        collection:    chromadb.Collection,
        top_k:         int   = None,
        n_paraphrases: int   = 5,
        gap_threshold: float = None,
    ):
        self.collection    = collection
        self.top_k         = top_k or CONFIG.default_top_k
        self.n_paraphrases = n_paraphrases
        self.gap_threshold = gap_threshold or CONFIG.retrieval_gap_score_threshold

        # No paraphrase model loaded — generation is rule-based
        # No embedding function loaded — ChromaDB uses its own (BGE)

        logger.info(
            f"RetrievalGapProbe initialized: top_k={self.top_k}, "
            f"n_paraphrases={n_paraphrases}, "
            f"gap_threshold={self.gap_threshold} "
            f"(paraphrase strategy: rule-based, no dim mismatch possible)"
        )

    def _get_top_ids(self, query: str) -> list[str]:
        """
        Retrieve top-k document IDs for a query.

        Uses query_texts= exclusively — ChromaDB applies its own embedding
        function (set at collection creation time, BGE 768-dim).
        Never passes raw embeddings — eliminates dimension mismatch entirely.
        """
        n = min(self.top_k, self.collection.count())
        if n == 0:
            return []

        results = self.collection.query(
            query_texts=[query],      # ← always query_texts, never query_embeddings
            n_results=n,
            include=["documents"],
        )
        return results["ids"][0]

    def _compute_rank_delta(
        self,
        original_ids:   list[str],
        paraphrase_ids: list[str],
    ) -> float:
        """
        Rank degradation between original and paraphrase retrieval.

        For each doc in original top-k:
          - Present in paraphrase results → delta = |rank_orig - rank_para|
          - Missing from paraphrase results → delta = top_k (max penalty)

        Returns mean delta normalised to [0, 1].
        """
        if not original_ids:
            return 0.0

        deltas = []
        for rank_orig, doc_id in enumerate(original_ids):
            if doc_id in paraphrase_ids:
                rank_para = paraphrase_ids.index(doc_id)
                deltas.append(abs(rank_orig - rank_para))
            else:
                deltas.append(self.top_k)

        max_possible = self.top_k * len(original_ids)
        if max_possible == 0:
            return 0.0
        return sum(deltas) / max_possible

    def probe_query(self, query: str) -> RetrievalGapResult:
        """Run retrieval gap detection on a single query."""
        original_ids = self._get_top_ids(query)
        paraphrases  = generate_paraphrases(query, self.n_paraphrases)

        paraphrase_top_ids = []
        rank_deltas        = []
        all_missed         = set()

        for para in paraphrases:
            para_ids = self._get_top_ids(para)
            paraphrase_top_ids.append(para_ids)

            delta = self._compute_rank_delta(original_ids, para_ids)
            rank_deltas.append(delta)

            missed = set(original_ids) - set(para_ids)
            all_missed.update(missed)

        gap_score = float(np.mean(rank_deltas)) if rank_deltas else 0.0
        is_gap    = gap_score > self.gap_threshold

        if is_gap:
            evidence = (
                f"Retrieval gap detected: mean rank delta={gap_score:.4f} "
                f"(threshold={self.gap_threshold}). "
                f"Docs consistently missed across paraphrases: {list(all_missed)}. "
                f"Paraphrases tested: {paraphrases}"
            )
        else:
            evidence = (
                f"Retrieval stable across {len(paraphrases)} paraphrases. "
                f"Mean rank delta={gap_score:.4f} (threshold={self.gap_threshold})"
            )

        return RetrievalGapResult(
            original_query     = query,
            paraphrases        = paraphrases,
            original_top_ids   = original_ids,
            paraphrase_top_ids = paraphrase_top_ids,
            rank_deltas        = [round(d, 4) for d in rank_deltas],
            gap_score          = round(gap_score, 4),
            is_gap             = is_gap,
            missed_on_paraphrase = list(all_missed),
            evidence           = evidence,
        )

    def run(self, queries: list[str]) -> RetrievalGapReport:
        """Run retrieval gap probe on all queries."""
        results = []
        for query in queries:
            result = self.probe_query(query)
            results.append(result)
            logger.debug(
                f"RG | '{query[:50]}' | gap={result.is_gap} | "
                f"score={result.gap_score:.4f}"
            )

        gap_queries = [r for r in results if r.is_gap]
        gap_rate    = len(gap_queries) / len(results) if results else 0.0
        mean_gap    = float(np.mean([r.gap_score for r in results])) if results else 0.0

        report = RetrievalGapReport(
            total_queries  = len(queries),
            gap_queries    = len(gap_queries),
            gap_rate       = round(gap_rate, 4),
            mean_gap_score = round(mean_gap, 4),
            results        = results,
            config_used    = {
                "top_k":            self.top_k,
                "n_paraphrases":    self.n_paraphrases,
                "gap_threshold":    self.gap_threshold,
                "paraphrase_strategy": "rule_based_lexical",
                "embedding_model":  CONFIG.embedding_model,
                "dim_mismatch_risk": "none — query_texts only",
            },
        )

        logger.info(
            f"RetrievalGap complete: {len(gap_queries)}/{len(queries)} gaps "
            f"({gap_rate*100:.1f}%) | mean_score={mean_gap:.4f}"
        )
        return report
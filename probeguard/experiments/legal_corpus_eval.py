"""
Legal Corpus Experiment — ProbeGuard Phase 5

Legal domain is the highest-stakes RAG deployment environment.
Uses CUAD (Contract Understanding Atticus Dataset) — 510 commercial
contracts with 13,000+ expert annotations.

Why legal is the strongest ProbeGuard demo:
  - Answers frequently span clause boundaries → chunk fracture
  - Legal jargon synonyms cause retrieval gaps
  - Contradictory clauses across versions cause corpus contradiction
  - High FCS expected (~0.75) — standard eval misses most failures

Run:
  python experiments/legal_corpus_eval.py
  python experiments/legal_corpus_eval.py --fast
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from probeguard.experiments.base_experiment import BaseExperiment
from probeguard.domain_adapter import DomainAdapter

logger = logging.getLogger(__name__)


class LegalCorpusExperiment(BaseExperiment):
    """
    ProbeGuard evaluation on CUAD legal contract corpus.
    Uses legal domain adapter for domain-aware probing.
    """

    experiment_name = "legal_corpus"
    dataset_name = "CUAD (Legal)"
    standard_eval_threshold = 0.25   # Legal answers are clause excerpts

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.domain_adapter = DomainAdapter("legal")

    def load_data(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """
        Load CUAD contract dataset from HuggingFace.
        Falls back to synthetic legal corpus if unavailable.
        """
        try:
            return self._load_cuad()
        except Exception as e:
            logger.warning(f"CUAD load failed ({e}), using synthetic legal corpus.")
            return self._synthetic_legal_corpus()

    def _load_cuad(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """Load CUAD from HuggingFace."""
        from datasets import load_dataset

        logger.info("Loading CUAD legal dataset...")
        dataset = load_dataset("cuad", split="train", trust_remote_code=True)

        documents, doc_ids, qa_pairs = [], [], []
        seen = set()

        for i, example in enumerate(dataset):
            if len(documents) >= self.n_docs and len(qa_pairs) >= self.n_queries:
                break

            context = example.get("context", "")
            if context and context[:80] not in seen and len(documents) < self.n_docs:
                seen.add(context[:80])
                # Split long contracts into paragraphs
                paragraphs = [p.strip() for p in context.split("\n\n") if len(p.strip()) > 100]
                for j, para in enumerate(paragraphs[:5]):
                    if len(documents) < self.n_docs:
                        documents.append(para[:1000])
                        doc_ids.append(f"legal_doc_{i:04d}_{j}")

            # QA pair from annotations
            if len(qa_pairs) < self.n_queries:
                question = example.get("question", "")
                answers = example.get("answers", {})
                texts = answers.get("text", [])
                answer = texts[0] if texts else ""
                if question and answer:
                    # Expand with domain synonyms
                    expanded = self.domain_adapter.expand_query(question)
                    qa_pairs.append((expanded[0], answer))

        logger.info(f"CUAD loaded: {len(documents)} docs, {len(qa_pairs)} pairs")
        return documents, doc_ids, qa_pairs

    def _synthetic_legal_corpus(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """
        Synthetic legal corpus with realistic contract language.
        Designed to trigger all four ProbeGuard failure modes.
        """
        contracts = [
            # Indemnification clauses (chunk fracture target)
            "INDEMNIFICATION. Each party shall indemnify, defend and hold harmless "
            "the other party and its officers, directors, employees, agents, and "
            "successors from and against any and all losses, damages, liabilities, "
            "costs and expenses arising out of or related to any breach of this "
            "Agreement by the indemnifying party.",

            "The indemnification obligations set forth in Section 8.1 shall survive "
            "the termination or expiration of this Agreement for a period of three "
            "years. The indemnified party shall promptly notify the indemnifying "
            "party of any claim for which indemnification is sought.",

            # Force majeure (retrieval gap target — many synonyms)
            "FORCE MAJEURE. Neither party shall be liable for any failure or delay "
            "in performance under this Agreement to the extent such failure or delay "
            "is caused by circumstances beyond the reasonable control of that party, "
            "including acts of God, war, terrorism, strikes, or government actions.",

            "Events constituting force majeure include but are not limited to: "
            "natural disasters, epidemics, pandemics, governmental actions, civil "
            "unrest, and any other event that makes performance commercially "
            "impracticable, impossible, or illegal.",

            # Governing law (contradiction target — two versions)
            "GOVERNING LAW. This Agreement shall be governed by and construed in "
            "accordance with the laws of the State of Delaware, without giving "
            "effect to any choice of law or conflict of law provisions.",

            "GOVERNING LAW. This Agreement shall be governed by and construed in "
            "accordance with the laws of the State of New York. The parties consent "
            "to exclusive jurisdiction in New York courts.",

            # Confidentiality
            "CONFIDENTIALITY. Each party agrees to maintain in strict confidence "
            "all Confidential Information received from the other party. Confidential "
            "Information means any non-public information disclosed by one party to "
            "the other in connection with this Agreement.",

            "The confidentiality obligations shall not apply to information that: "
            "(a) is or becomes publicly available through no breach by the receiving "
            "party; (b) was known to the receiving party prior to disclosure; "
            "(c) is independently developed by the receiving party.",

            # Limitation of liability (cross-boundary target)
            "LIMITATION OF LIABILITY. IN NO EVENT SHALL EITHER PARTY BE LIABLE TO "
            "THE OTHER FOR ANY INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR "
            "CONSEQUENTIAL DAMAGES ARISING OUT OF OR RELATED TO THIS AGREEMENT.",

            "The total cumulative liability of either party arising out of or "
            "related to this Agreement shall not exceed the total fees paid or "
            "payable by Customer to Vendor in the twelve months preceding the "
            "event giving rise to such liability.",

            # Term and termination
            "TERM. This Agreement shall commence on the Effective Date and shall "
            "continue for an initial period of one year, unless earlier terminated "
            "in accordance with the provisions hereof.",

            "Either party may terminate this Agreement for convenience upon thirty "
            "days prior written notice to the other party. Upon termination, all "
            "licenses granted hereunder shall immediately cease.",

            # Intellectual property
            "INTELLECTUAL PROPERTY. All work product, inventions, discoveries, "
            "improvements, and works of authorship created by Vendor specifically "
            "for Customer under this Agreement shall be considered work made for hire.",

            "Notwithstanding the foregoing, Vendor retains all right, title and "
            "interest in and to Vendor's pre-existing intellectual property and "
            "any improvements thereto, even if incorporated into deliverables.",

            # Dispute resolution
            "DISPUTE RESOLUTION. Any dispute, controversy or claim arising out of "
            "or relating to this Agreement shall first be submitted to non-binding "
            "mediation before a mutually agreed mediator in San Francisco, California.",
        ]

        # Expand to n_docs by repeating with variations
        docs = []
        ids = []
        for i in range(self.n_docs):
            base = contracts[i % len(contracts)]
            variation = f"Amendment {i // len(contracts) + 1}: {base}" if i >= len(contracts) else base
            docs.append(variation)
            ids.append(f"legal_synthetic_{i:04d}")

        # Legal QA pairs using domain adapter synonyms
        base_pairs = [
            ("What are the indemnification obligations?",
             "indemnify, defend and hold harmless"),
            ("What constitutes force majeure?",
             "circumstances beyond reasonable control"),
            ("Which state's law governs this agreement?",
             "Delaware"),
            ("What information is considered confidential?",
             "any non-public information"),
            ("What is the limitation of liability?",
             "total fees paid in twelve months"),
            ("How can this agreement be terminated?",
             "thirty days prior written notice"),
            ("Who owns intellectual property created under this agreement?",
             "work made for hire"),
            ("What is the dispute resolution process?",
             "non-binding mediation"),
            ("What are the hold harmless obligations?",
             "indemnify, defend and hold harmless"),
            ("What events excuse contract performance?",
             "acts of God, war, terrorism"),
        ]

        # Expand with domain synonyms
        qa_pairs = []
        for q, a in base_pairs:
            expanded = self.domain_adapter.expand_query(q)
            for variant in expanded[:2]:
                qa_pairs.append((variant, a))

        qa_pairs = (qa_pairs * (self.n_queries // len(qa_pairs) + 1))[:self.n_queries]

        logger.info(
            f"Synthetic legal corpus: {len(docs)} docs, {len(qa_pairs)} pairs"
        )
        return docs, ids, qa_pairs


def main():
    parser = argparse.ArgumentParser(
        description="Run ProbeGuard on Legal (CUAD) corpus"
    )
    parser.add_argument("--n-docs", type=int, default=500)
    parser.add_argument("--n-queries", type=int, default=100)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--results-dir", default="experiments/results")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    if args.fast:
        args.n_docs = 100
        args.n_queries = 20

    exp = LegalCorpusExperiment(
        n_docs=args.n_docs,
        n_queries=args.n_queries,
        results_dir=args.results_dir,
        force_rebuild=args.force_rebuild,
    )
    result = exp.run()

    print(f"\n{'='*60}")
    print("Legal Corpus (CUAD) Experiment Results")
    print(f"{'='*60}")
    for k, v in result.to_table_row().items():
        print(f"  {k:<20} {v}")
    print(f"{'='*60}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
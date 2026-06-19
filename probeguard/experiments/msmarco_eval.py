"""
MS-MARCO Experiment — ProbeGuard Phase 5

MS-MARCO tests all four failure modes at scale.
Real Bing search queries — the most production-realistic benchmark.

Dataset: MS-MARCO passage ranking
  - 8.8M passages
  - Real user queries
  - We sample 500 passages, 100 queries

Expected results:
  - Combined adversarial failure rate: ~55%
  - Standard failure rate: ~30%
  - FCS: ~0.60

Run:
  python experiments/msmarco_eval.py
  python experiments/msmarco_eval.py --fast
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from probeguard.experiments.base_experiment import BaseExperiment

logger = logging.getLogger(__name__)


class MSMARCOExperiment(BaseExperiment):
    """
    ProbeGuard evaluation on MS-MARCO passage retrieval benchmark.
    """

    experiment_name = "msmarco"
    dataset_name = "MS-MARCO"
    standard_eval_threshold = 0.20   # MS-MARCO answers are slightly longer

    def load_data(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """
        Load MS-MARCO from HuggingFace.
        Uses ms_marco v2.1 passage subset.
        """
        logger.info("Loading MS-MARCO from HuggingFace datasets...")
        from datasets import load_dataset

        dataset = load_dataset(
            "ms_marco",
            "v2.1",
            split="validation",
            trust_remote_code=True,
        )

        documents, doc_ids, qa_pairs = [], [], []
        seen_texts = set()

        for i, example in enumerate(dataset):
            if len(qa_pairs) >= self.n_queries and len(documents) >= self.n_docs:
                break

            # Extract passages as documents
            passages = example.get("passages", {})
            passage_texts = passages.get("passage_text", [])
            passage_urls = passages.get("url", [])
            is_selected = passages.get("is_selected", [])

            for j, (ptext, url) in enumerate(
                zip(passage_texts, passage_urls)
            ):
                key = ptext[:80]
                if key not in seen_texts and len(documents) < self.n_docs:
                    seen_texts.add(key)
                    documents.append(str(ptext)[:800])
                    doc_ids.append(f"msmarco_doc_{i:04d}_{j}")

            # QA pair — use first selected passage answer
            if len(qa_pairs) < self.n_queries:
                query = example.get("query", "")
                answers = example.get("answers", [])
                answer = answers[0] if answers else ""

                if query and answer and answer.lower() != "no answer present.":
                    qa_pairs.append((query, answer))

        if len(documents) < 10:
            logger.warning("MS-MARCO: using synthetic fallback")
            documents, doc_ids, qa_pairs = self._synthetic_fallback()

        logger.info(
            f"MS-MARCO loaded: {len(documents)} docs, "
            f"{len(qa_pairs)} QA pairs"
        )
        return documents, doc_ids, qa_pairs

    def _synthetic_fallback(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        facts = [
            ("How long does it take to cook a turkey?",
             "3 to 4 hours",
             "A 12-15 pound turkey takes 3 to 4 hours to cook at 325°F."),
            ("What temperature should chicken be cooked to?",
             "165 degrees Fahrenheit",
             "Chicken should reach an internal temperature of 165°F to be safe."),
            ("How much water should you drink per day?",
             "8 glasses",
             "Health experts recommend drinking 8 glasses of water per day."),
            ("What is the boiling point of water?",
             "100 degrees Celsius",
             "Water boils at 100 degrees Celsius at sea level atmospheric pressure."),
            ("How many calories are in an apple?",
             "95 calories",
             "A medium apple contains approximately 95 calories."),
            ("What is the fastest land animal?",
             "cheetah",
             "The cheetah is the fastest land animal reaching speeds of 70 mph."),
            ("How tall is Mount Everest?",
             "8848 metres",
             "Mount Everest stands at 8,848 metres above sea level."),
            ("What is the currency of Japan?",
             "yen",
             "Japan's currency is the yen, abbreviated as JPY."),
            ("How many bones are in the human body?",
             "206",
             "The adult human body has 206 bones."),
            ("What is photosynthesis?",
             "process by which plants make food",
             "Photosynthesis is the process by which plants use sunlight to make glucose."),
        ]
        docs = [f[2] for f in facts]
        ids = [f"synth_msmarco_{i:03d}" for i in range(len(docs))]
        pairs = [(f[0], f[1]) for f in facts]
        n = max(self.n_docs, self.n_queries)
        multiplier = (n // len(docs)) + 1
        return (
            (docs * multiplier)[:self.n_docs],
            ([f"{sid}_{k}" for k in range(multiplier) for sid in ids])[:self.n_docs],
            (pairs * multiplier)[:self.n_queries],
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run ProbeGuard on MS-MARCO benchmark"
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

    exp = MSMARCOExperiment(
        n_docs=args.n_docs,
        n_queries=args.n_queries,
        results_dir=args.results_dir,
        force_rebuild=args.force_rebuild,
    )
    result = exp.run()

    print(f"\n{'='*60}")
    print("MS-MARCO Experiment Results")
    print(f"{'='*60}")
    for k, v in result.to_table_row().items():
        print(f"  {k:<20} {v}")
    print(f"{'='*60}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
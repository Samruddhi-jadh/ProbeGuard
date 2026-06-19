"""
TriviaQA Experiment — ProbeGuard Phase 5

TriviaQA tests retrieval gap — trivia questions use domain jargon
and synonyms that paraphrase-sensitive retrievers fail on.

Dataset: TriviaQA rc (reading comprehension setting)
  - 95k QA pairs
  - Wikipedia + web evidence documents
  - We use 500 docs, 100 queries

Expected results:
  - Retrieval gap rate: ~38% (highest of all benchmarks — synonym sensitivity)
  - Standard eval failure rate: ~22%
  - FCS: ~0.65

Run:
  python experiments/triviaqa_eval.py
  python experiments/triviaqa_eval.py --fast
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from probeguard.experiments.base_experiment import BaseExperiment

logger = logging.getLogger(__name__)


class TriviaQAExperiment(BaseExperiment):
    """
    ProbeGuard evaluation on TriviaQA reading comprehension benchmark.
    """

    experiment_name = "triviaqa"
    dataset_name = "TriviaQA"
    standard_eval_threshold = 0.15  # Trivia answers are short fact

    def load_data(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """
        Load TriviaQA from HuggingFace.
        Uses 'rc' (reading comprehension) subset with Wikipedia evidence.
        """
        logger.info("Loading TriviaQA from HuggingFace datasets...")
        from datasets import load_dataset

        dataset = load_dataset(
            "trivia_qa",
            "rc",
            split="validation",
            trust_remote_code=True,
        )

        documents, doc_ids, qa_pairs = [], [], []
        seen_ids = set()

        for i, example in enumerate(dataset):
            if len(qa_pairs) >= self.n_queries and len(documents) >= self.n_docs:
                break

            # Extract Wikipedia search results as documents
            wiki_pages = example.get("search_results", {})
            if isinstance(wiki_pages, dict):
                descriptions = wiki_pages.get("description", [])
                search_ids = wiki_pages.get("filename", [])

                for j, (desc, sid) in enumerate(
                    zip(descriptions, search_ids)
                ):
                    if (
                        desc
                        and sid not in seen_ids
                        and len(documents) < self.n_docs
                    ):
                        seen_ids.add(sid)
                        documents.append(str(desc)[:1000])
                        doc_ids.append(f"trivia_doc_{i:04d}_{j}")

            # Extract QA pair
            if len(qa_pairs) < self.n_queries:
                question = example.get("question", "")
                answer_obj = example.get("answer", {})
                # TriviaQA has multiple valid answers
                aliases = answer_obj.get("aliases", [])
                value = answer_obj.get("value", "")
                answer = value if value else (aliases[0] if aliases else "")

                if question and answer:
                    qa_pairs.append((question, answer))

        # Fallback: if not enough data, pad with synthetic
        if len(documents) < 10:
            logger.warning(
                "TriviaQA: insufficient data loaded, using synthetic fallback"
            )
            documents, doc_ids, qa_pairs = self._synthetic_fallback()

        logger.info(
            f"TriviaQA loaded: {len(documents)} docs, "
            f"{len(qa_pairs)} QA pairs"
        )
        return documents, doc_ids, qa_pairs

    def _synthetic_fallback(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """Synthetic TriviaQA-style data for offline/CI runs."""
        facts = [
            ("What is the capital of France?", "Paris",
            "Paris is the capital and largest city of France, located in northern France."),
            ("Who wrote Hamlet?", "William Shakespeare",
            "William Shakespeare wrote Hamlet around 1600-1601. It is his longest play."),
            ("What element has atomic number 79?", "Gold",
            "Gold has atomic number 79 and symbol Au. It is a dense, soft, shiny metal."),
            ("What is the speed of light?", "299792458 metres per second",
            "Light travels at 299,792,458 metres per second in vacuum."),
            ("Who painted the Mona Lisa?", "Leonardo da Vinci",
            "Leonardo da Vinci painted the Mona Lisa between 1503 and 1519."),
            ("What year did World War II end?", "1945",
            "World War II ended in 1945 with Germany surrendering in May and Japan in September."),
            ("What is the chemical formula for water?", "H2O",
            "Water has chemical formula H2O, consisting of two hydrogen and one oxygen atom."),
            ("Who discovered penicillin?", "Alexander Fleming",
            "Alexander Fleming discovered penicillin in 1928 at St Mary's Hospital London."),
            ("What is the largest planet?", "Jupiter",
            "Jupiter is the largest planet, with mass greater than all other planets combined."),
            ("Who invented the telephone?", "Alexander Graham Bell",
            "Alexander Graham Bell patented the telephone in 1876."),
        ]

        base_docs  = [f[2] for f in facts]
        base_pairs = [(f[0], f[1]) for f in facts]

        # ── Expand to requested sizes with guaranteed len(docs) == len(ids) ──────
        docs, ids, pairs = [], [], []

        # Repeat base until we hit n_docs — enumerate gives unique sequential IDs
        for i in range(self.n_docs):
            docs.append(base_docs[i % len(base_docs)])
            ids.append(f"synth_trivia_{i:04d}")          # unique per index, no mismatch

        for i in range(self.n_queries):
            pairs.append(base_pairs[i % len(base_pairs)])

        # Guaranteed: len(docs) == len(ids) == self.n_docs
        assert len(docs) == len(ids), f"doc/id mismatch: {len(docs)} != {len(ids)}"

        return docs, ids, pairs


def main():
    parser = argparse.ArgumentParser(
        description="Run ProbeGuard on TriviaQA benchmark"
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

    exp = TriviaQAExperiment(
        n_docs=args.n_docs,
        n_queries=args.n_queries,
        results_dir=args.results_dir,
        force_rebuild=args.force_rebuild,
    )
    result = exp.run()

    print(f"\n{'='*60}")
    print("TriviaQA Experiment Results")
    print(f"{'='*60}")
    for k, v in result.to_table_row().items():
        print(f"  {k:<20} {v}")
    print(f"{'='*60}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
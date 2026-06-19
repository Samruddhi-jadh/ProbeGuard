"""
Biomedical Corpus Experiment — ProbeGuard Phase 5

Biomedical RAG is critical for clinical decision support.
Uses MedQA / PubMedQA for realistic clinical questions.

Why biomedical matters:
  - Dense jargon → worst retrieval gap rates
  - Drug interactions span multiple documents → chunk fracture
  - Contradictory clinical evidence is common in corpus
  - Production failures = patient safety risk

Expected results:
  - Retrieval gap rate: ~42% (highest — extreme synonym density)
  - Standard failure rate: ~35%
  - FCS: ~0.70

Run:
  python experiments/biomedical_corpus_eval.py
  python experiments/biomedical_corpus_eval.py --fast
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from probeguard.experiments.base_experiment import BaseExperiment
from probeguard.domain_adapter import DomainAdapter

logger = logging.getLogger(__name__)


class BiomedicalCorpusExperiment(BaseExperiment):
    """
    ProbeGuard evaluation on biomedical literature corpus.
    Uses PubMedQA or MedQA with biomedical domain adapter.
    """

    experiment_name = "biomedical_corpus"
    dataset_name = "PubMedQA (Biomedical)"
    standard_eval_threshold = 0.20   # Biomedical answers are medium length

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.domain_adapter = DomainAdapter("biomedical")

    def load_data(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        try:
            return self._load_pubmedqa()
        except Exception as e:
            logger.warning(f"PubMedQA load failed ({e}), using synthetic biomedical corpus.")
            return self._synthetic_biomedical_corpus()

    def _load_pubmedqa(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """Load PubMedQA from HuggingFace."""
        from datasets import load_dataset

        logger.info("Loading PubMedQA...")
        dataset = load_dataset(
            "pubmed_qa",
            "pqa_labeled",
            split="train",
            trust_remote_code=True,
        )

        documents, doc_ids, qa_pairs = [], [], []
        seen = set()

        for i, example in enumerate(dataset):
            if len(documents) >= self.n_docs and len(qa_pairs) >= self.n_queries:
                break

            # Context sentences as documents
            contexts = example.get("context", {})
            sentences = contexts.get("sentences", [])
            labels = contexts.get("labels", [])

            for j, sent_list in enumerate(sentences):
                text = " ".join(sent_list) if isinstance(sent_list, list) else str(sent_list)
                key = text[:80]
                if key not in seen and len(documents) < self.n_docs:
                    seen.add(key)
                    documents.append(text[:800])
                    doc_ids.append(f"pubmed_doc_{i:04d}_{j}")

            # QA pair
            if len(qa_pairs) < self.n_queries:
                question = example.get("question", "")
                long_answer = example.get("long_answer", "")
                if question and long_answer:
                    # Expand with biomedical synonyms
                    expanded = self.domain_adapter.expand_query(question)
                    qa_pairs.append((expanded[0], long_answer[:200]))

        logger.info(
            f"PubMedQA loaded: {len(documents)} docs, {len(qa_pairs)} pairs"
        )
        return documents, doc_ids, qa_pairs

    def _synthetic_biomedical_corpus(
        self,
    ) -> tuple[list[str], list[str], list[tuple[str, str]]]:
        """
        Synthetic biomedical corpus with realistic clinical content.
        Covers MeSH terminology, drug interactions, clinical findings.
        """
        passages = [
            # Myocardial infarction (retrieval gap: many synonyms)
            "Myocardial infarction, commonly known as heart attack, occurs when "
            "blood flow to part of the heart muscle is blocked. Treatment includes "
            "percutaneous coronary intervention and antiplatelet therapy.",

            "Acute myocardial infarction (MI) is diagnosed by elevated troponin "
            "levels and electrocardiographic changes. The condition results from "
            "coronary artery thrombosis and subsequent myocardial necrosis.",

            # Hypertension (cross-boundary answers)
            "Hypertension, or high blood pressure, affects approximately one billion "
            "people worldwide. First-line treatment includes ACE inhibitors, "
            "angiotensin receptor blockers, calcium channel blockers, and thiazide diuretics.",

            "Blood pressure greater than 130/80 mmHg is now classified as "
            "hypertension according to 2017 ACC/AHA guidelines. Lifestyle "
            "modifications include sodium restriction and regular aerobic exercise.",

            # Drug interactions (contradiction target)
            "Warfarin, an anticoagulant, should not be administered concurrently "
            "with aspirin due to increased bleeding risk. INR monitoring is "
            "essential for patients on warfarin therapy.",

            "Low-dose aspirin may be co-administered with warfarin in patients "
            "with mechanical heart valves when benefits outweigh risks. Close "
            "INR monitoring and dose adjustment are required.",

            # Diabetes mellitus (synonym-rich)
            "Type 2 diabetes mellitus (T2DM) is characterised by insulin resistance "
            "and relative insulin deficiency. Metformin remains first-line "
            "pharmacological therapy alongside lifestyle intervention.",

            "Glycated haemoglobin (HbA1c) below 7% is the target for most "
            "diabetic patients. SGLT2 inhibitors and GLP-1 receptor agonists "
            "provide cardiovascular benefits beyond glucose lowering.",

            # Stroke (clinical decision support)
            "Ischaemic stroke, also called cerebrovascular accident (CVA), requires "
            "immediate assessment using the NIHSS scale. Intravenous alteplase "
            "within 4.5 hours of onset improves neurological outcomes.",

            "Haemorrhagic transformation is a complication of thrombolytic therapy "
            "in stroke patients. Contraindications to tPA include recent surgery, "
            "uncontrolled hypertension, and prior intracranial haemorrhage.",

            # Antibiotics
            "Penicillin remains the drug of choice for group A streptococcal "
            "pharyngitis. Amoxicillin is preferred for paediatric patients due "
            "to superior palatability and equivalent efficacy.",

            "Antibiotic resistance is a major public health concern. Methicillin-"
            "resistant Staphylococcus aureus (MRSA) requires vancomycin or "
            "daptomycin for treatment.",

            # Cancer
            "Breast cancer screening with mammography reduces mortality in women "
            "aged 50-74. BRCA1/BRCA2 mutations confer significantly elevated "
            "lifetime risk of breast and ovarian cancer.",

            "HER2-positive breast cancer is treated with trastuzumab in combination "
            "with chemotherapy. The addition of pertuzumab improves progression-"
            "free survival in metastatic disease.",

            # Respiratory
            "Chronic obstructive pulmonary disease (COPD) is characterised by "
            "persistent airflow limitation. Inhaled bronchodilators and corticosteroids "
            "form the cornerstone of pharmacological management.",
        ]

        docs = []
        ids = []
        for i in range(self.n_docs):
            base = passages[i % len(passages)]
            docs.append(base)
            ids.append(f"biomedical_synthetic_{i:04d}")

        base_pairs = [
            ("What is the treatment for myocardial infarction?",
             "percutaneous coronary intervention"),
            ("What are first-line medications for hypertension?",
             "ACE inhibitors, angiotensin receptor blockers"),
            ("How is type 2 diabetes mellitus treated?",
             "Metformin"),
            ("What is the HbA1c target for diabetic patients?",
             "below 7%"),
            ("What is the treatment for ischaemic stroke?",
             "intravenous alteplase"),
            ("Which antibiotic treats MRSA?",
             "vancomycin or daptomycin"),
            ("What genes are associated with breast cancer risk?",
             "BRCA1/BRCA2"),
            ("What is the drug of choice for strep throat?",
             "Penicillin"),
            ("What drug interaction is dangerous with warfarin?",
             "aspirin"),
            ("How is COPD managed pharmacologically?",
             "inhaled bronchodilators and corticosteroids"),
        ]

        # Expand with biomedical synonyms
        qa_pairs = []
        for q, a in base_pairs:
            expanded = self.domain_adapter.expand_query(q)
            for variant in expanded[:2]:
                qa_pairs.append((variant, a))

        qa_pairs = (qa_pairs * (self.n_queries // len(qa_pairs) + 1))[:self.n_queries]

        logger.info(
            f"Synthetic biomedical corpus: {len(docs)} docs, {len(qa_pairs)} pairs"
        )
        return docs, ids, qa_pairs


def main():
    parser = argparse.ArgumentParser(
        description="Run ProbeGuard on Biomedical (PubMedQA) corpus"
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

    exp = BiomedicalCorpusExperiment(
        n_docs=args.n_docs,
        n_queries=args.n_queries,
        results_dir=args.results_dir,
        force_rebuild=args.force_rebuild,
    )
    result = exp.run()

    print(f"\n{'='*60}")
    print("Biomedical Corpus (PubMedQA) Experiment Results")
    print(f"{'='*60}")
    for k, v in result.to_table_row().items():
        print(f"  {k:<20} {v}")
    print(f"{'='*60}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
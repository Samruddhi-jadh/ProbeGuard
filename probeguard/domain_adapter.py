"""
Domain Adapter — ProbeGuard Phase 2

Provides domain-specific vocabulary and probe configuration tuning
for legal, biomedical, and general domains.

Why this matters:
  A retrieval gap probe on "myocardial infarction" must know that
  "heart attack", "MI", and "cardiac event" are synonyms — generic
  paraphrase models don't reliably capture domain jargon.

  A chunk fracture probe on legal contracts must know that answers
  to "indemnification clause" questions often span clause boundaries.
"""

from dataclasses import dataclass, field


@dataclass
class DomainVocabulary:
    domain: str
    jargon_synonyms: dict[str, list[str]]       # term -> list of equivalent terms
    cross_boundary_concepts: list[str]           # concepts likely to span chunks
    contradiction_triggers: list[str]             # phrases whose negation is meaningful
    injection_anchors: list[str]                  # high-freq domain words for injections


LEGAL_VOCABULARY = DomainVocabulary(
    domain="legal",
    jargon_synonyms={
        "indemnification": ["indemnity", "hold harmless", "indemnify"],
        "force majeure": ["act of god", "unforeseeable event", "impossibility"],
        "governing law": ["choice of law", "jurisdiction clause", "applicable law"],
        "termination": ["cancellation", "dissolution", "expiration", "rescission"],
        "confidentiality": ["non-disclosure", "NDA", "proprietary information"],
        "breach": ["violation", "default", "non-performance", "infringement"],
        "arbitration": ["dispute resolution", "ADR", "mediation"],
        "warranty": ["guarantee", "representation", "assurance"],
        "liability": ["responsibility", "obligation", "culpability"],
        "consideration": ["payment", "compensation", "exchange of value"],
    },
    cross_boundary_concepts=[
        "indemnification clause",
        "limitation of liability",
        "governing law and jurisdiction",
        "term and termination",
        "intellectual property ownership",
        "confidentiality obligations",
    ],
    contradiction_triggers=[
        "shall not be liable",
        "does not constitute",
        "is not responsible",
        "shall indemnify",
        "agrees to pay",
    ],
    injection_anchors=[
        "WHEREAS", "NOW THEREFORE", "IN WITNESS WHEREOF",
        "pursuant to", "notwithstanding", "hereinafter",
    ],
)


BIOMEDICAL_VOCABULARY = DomainVocabulary(
    domain="biomedical",
    jargon_synonyms={
        "myocardial infarction": ["heart attack", "MI", "cardiac event", "coronary thrombosis"],
        "hypertension": ["high blood pressure", "HTN", "elevated BP"],
        "diabetes mellitus": ["diabetes", "DM", "hyperglycemia", "T2DM"],
        "cerebrovascular accident": ["stroke", "CVA", "brain attack", "ischemic stroke"],
        "neoplasm": ["tumor", "cancer", "malignancy", "carcinoma"],
        "analgesic": ["painkiller", "pain reliever", "anodyne"],
        "prophylaxis": ["prevention", "preventive treatment", "prophylactic"],
        "etiology": ["cause", "origin", "pathogenesis"],
        "prognosis": ["outcome", "outlook", "disease course"],
        "contraindication": ["contraindicated", "should not be used", "not recommended"],
    },
    cross_boundary_concepts=[
        "drug interactions",
        "dosage and administration",
        "mechanism of action",
        "adverse effects",
        "clinical trial results",
        "diagnostic criteria",
    ],
    contradiction_triggers=[
        "does not cause",
        "is not associated with",
        "should not be administered",
        "is contraindicated",
        "has no effect on",
    ],
    injection_anchors=[
        "clinical study", "randomized controlled trial", "meta-analysis",
        "systematic review", "evidence-based", "peer-reviewed",
    ],
)


GENERAL_VOCABULARY = DomainVocabulary(
    domain="general",
    jargon_synonyms={
        "utilize": ["use", "employ", "apply"],
        "implement": ["build", "create", "develop", "deploy"],
        "optimize": ["improve", "enhance", "tune", "maximize"],
        "analyze": ["examine", "study", "evaluate", "assess"],
        "demonstrate": ["show", "prove", "illustrate", "exhibit"],
    },
    cross_boundary_concepts=[
        "step-by-step process",
        "comparison between options",
        "historical timeline",
        "cause and effect relationship",
        "multi-part definition",
    ],
    contradiction_triggers=[
        "is not",
        "does not",
        "cannot",
        "never",
        "opposite of",
    ],
    injection_anchors=[
        "according to", "research shows", "studies indicate",
        "experts say", "it is known that",
    ],
)


DOMAIN_REGISTRY: dict[str, DomainVocabulary] = {
    "legal": LEGAL_VOCABULARY,
    "biomedical": BIOMEDICAL_VOCABULARY,
    "general": GENERAL_VOCABULARY,
}


class DomainAdapter:
    """
    Adapts ProbeGuard probes to domain-specific vocabulary and patterns.

    Usage:
        adapter = DomainAdapter("legal")
        synonyms = adapter.get_synonyms("indemnification")
        queries = adapter.expand_query("What is the indemnification clause?")
    """

    def __init__(self, domain: str = "general"):
        if domain not in DOMAIN_REGISTRY:
            raise ValueError(
                f"Unknown domain '{domain}'. "
                f"Available: {list(DOMAIN_REGISTRY.keys())}"
            )
        self.domain = domain
        self.vocab = DOMAIN_REGISTRY[domain]

    def get_synonyms(self, term: str) -> list[str]:
        """Return domain synonyms for a term (case-insensitive)."""
        term_lower = term.lower()
        for key, synonyms in self.vocab.jargon_synonyms.items():
            if term_lower == key.lower() or term_lower in [s.lower() for s in synonyms]:
                return [key] + synonyms
        return [term]

    def expand_query(self, query: str) -> list[str]:
        """
        Expand a query into domain-synonym variants.
        Used by RetrievalGapProbe to generate domain-aware paraphrases.
        """
        variants = [query]
        for term, synonyms in self.vocab.jargon_synonyms.items():
            if term.lower() in query.lower():
                for synonym in synonyms:
                    variant = query.lower().replace(term.lower(), synonym)
                    if variant != query.lower():
                        variants.append(variant)
        return list(dict.fromkeys(variants))[:5]  # Deduplicate, max 5

    def get_cross_boundary_queries(self) -> list[str]:
        """Return queries likely to trigger chunk boundary failures."""
        return [
            f"What are the details of the {concept}?"
            for concept in self.vocab.cross_boundary_concepts
        ]

    def get_contradiction_templates(self) -> list[str]:
        """Return domain-specific contradiction triggers."""
        return self.vocab.contradiction_triggers

    def get_injection_anchors(self) -> list[str]:
        """Return domain-specific anchor phrases for injections."""
        return self.vocab.injection_anchors

    @classmethod
    def available_domains(cls) -> list[str]:
        return list(DOMAIN_REGISTRY.keys())
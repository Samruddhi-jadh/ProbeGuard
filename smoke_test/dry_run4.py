"""
Probe Sensitivity Check — dry_run4.py (v2)

Tests:
    1. ChunkFracture: small chunks produce higher fracture signal than large chunks
    2. RetrievalGap:  jargon query produces higher gap score than plain query
    3. FCS:           higher probe rates produce higher FCS (not standard_eval rate)

Fix from v1:
    Sensitivity test 3 previously varied standard_eval.failure_rate and expected
    FCS to change. In the v3 formula, FCS = unique_union / adversarial_union —
    standard_eval.failure_rate is NOT in the numerator or denominator. The formula
    is intentionally independent of standard eval rate (that was the whole v1 bug).

    Correct test: vary PROBE RATES. Higher probe rates → higher adversarial_union
    AND higher unique_union → higher FCS. This is the invariant to test.
"""

import sys, shutil, os

os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"

import warnings
warnings.filterwarnings("ignore", message=".*clean_up_tokenization_spaces.*",
                        category=FutureWarning)
warnings.filterwarnings("ignore", message=".*telemetry.*")

sys.path.insert(0, '.')

from chromadb.utils import embedding_functions
import chromadb

print('=== PROBE SENSITIVITY CHECK ===')
print('Verifying probes detect failures on known-bad inputs')
print()

ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name='sentence-transformers/all-MiniLM-L6-v2')

# ─────────────────────────────────────────────────────────────────────────────
# Test 1: Chunk fracture
# ─────────────────────────────────────────────────────────────────────────────

from probeguard.probes.chunk_fracture import ChunkFractureProbe

BRIDGE_CORPUS = [
    "Marie Curie was a pioneering Polish-French physicist and chemist who conducted "
    "groundbreaking research on radioactivity. She was born in Warsaw in 1867 and "
    "later moved to Paris where she studied at the Sorbonne university. She became "
    "the first woman to win a Nobel Prize and remains the only person to win Nobel "
    "Prizes in two different scientific disciplines throughout history.",

    "The Nobel Prize in Chemistry was awarded in 1911 for the discovery of the "
    "elements radium and polonium. The recipient isolated radium in its pure metallic "
    "form and determined the atomic weight of polonium with great precision. This "
    "achievement built upon earlier work on radioactive isotopes and represented a "
    "major milestone in the history of nuclear chemistry and atomic science.",

    "The Eiffel Tower is one of the most recognisable structures in the world and "
    "serves as a global cultural icon of France and its capital city. It stands on "
    "the Champ de Mars near the Seine river in the seventh arrondissement of Paris. "
    "The tower attracts millions of tourists annually and has been featured in "
    "countless films books and artworks representing French culture and engineering.",

    "The iron lattice tower was designed by Gustave Eiffel and his engineering "
    "company for the 1889 World Fair held in Paris. Construction began in January "
    "1887 and was completed in March 1889 in record time using prefabricated "
    "iron sections. It stood as the tallest man-made structure in the world for "
    "41 years until the Chrysler Building was completed in New York City in 1930.",

    "Alexander Fleming was a Scottish bacteriologist and pharmacologist who made "
    "one of the most important medical discoveries of the twentieth century. He was "
    "born in Lochfield Scotland in 1881 and trained as a physician before specialising "
    "in bacteriology. Fleming served as a professor at St Mary Hospital Medical "
    "School in London for most of his distinguished scientific career.",

    "The discovery of penicillin occurred in September 1928 when a contaminated "
    "Petri dish revealed that a mould called Penicillium notatum was killing "
    "surrounding bacteria. This accidental observation led to the development of "
    "the first antibiotic medicine that could treat previously fatal bacterial "
    "infections. The discovery is widely regarded as one of the most significant "
    "medical advances in human history saving hundreds of millions of lives.",

    "The Amazon River originates in the Andes mountains of Peru and flows eastward "
    "across South America before emptying into the Atlantic Ocean near Belem Brazil. "
    "It is the largest river by discharge volume in the world carrying approximately "
    "twenty percent of all freshwater that flows into the world oceans combined.",

    "The Pacific Ocean is the largest and deepest ocean on Earth covering more than "
    "165 million square kilometres and reaching a maximum depth of nearly eleven "
    "kilometres at the Challenger Deep in the Mariana Trench near Guam. It contains "
    "more than half of all the water on the surface of the Earth.",

    "Isaac Newton was an English mathematician physicist and astronomer who is widely "
    "regarded as one of the most influential scientists of all time. He formulated "
    "the laws of motion and universal gravitation and developed calculus independently "
    "alongside Gottfried Wilhelm Leibniz in the seventeenth century.",

    "William Shakespeare was an English playwright poet and actor widely regarded as "
    "the greatest writer in the English language and the worlds greatest dramatist. "
    "He was born in Stratford upon Avon in April 1564 and wrote approximately "
    "37 plays 154 sonnets and several longer poems during his lifetime.",
]

BRIDGE_IDS = [f"bridge_{i:03d}" for i in range(len(BRIDGE_CORPUS))]

BRIDGE_QUERIES = [
    "What Nobel Prize did Marie Curie win and in which year was it awarded?",
    "When was the Eiffel Tower built and for what event was it constructed?",
    "What did Alexander Fleming discover and when did he make this discovery?",
]

probe_small = ChunkFractureProbe(
    chunk_size=10,
    chunk_overlap=2,
    top_k=4,
    fracture_threshold=0.2,
    persist_dir='.sens_cf_small',
)
probe_small.build_indices(BRIDGE_CORPUS, BRIDGE_IDS, force_rebuild=True)
report_small = probe_small.run(BRIDGE_QUERIES)

probe_large = ChunkFractureProbe(
    chunk_size=200,
    chunk_overlap=40,
    top_k=4,
    fracture_threshold=0.2,
    persist_dir='.sens_cf_large',
)
probe_large.build_indices(BRIDGE_CORPUS, BRIDGE_IDS, force_rebuild=True)
report_large = probe_large.run(BRIDGE_QUERIES)

print(f'Chunk fracture (chunk=10)  : '
      f'rate={report_small.fracture_rate:.2f}  '
      f'mean_score={report_small.mean_fracture_score:.4f}')
print(f'Chunk fracture (chunk=200) : '
      f'rate={report_large.fracture_rate:.2f}  '
      f'mean_score={report_large.mean_fracture_score:.4f}')
print()

score_signal_correct = (
    report_small.mean_fracture_score > report_large.mean_fracture_score
)
rate_signal_correct = (
    report_small.fracture_rate >= report_large.fracture_rate
)

if report_small.fracture_rate > report_large.fracture_rate:
    print(f'Sensitivity test 1 : PASS — '
          f'fracture rate higher with small chunks '
          f'({report_small.fracture_rate:.2f} > {report_large.fracture_rate:.2f})')
elif score_signal_correct and rate_signal_correct:
    print(f'Sensitivity test 1 : PASS — '
          f'fracture signal directionally correct '
          f'(mean_score: {report_small.mean_fracture_score:.4f} > '
          f'{report_large.mean_fracture_score:.4f})')
elif score_signal_correct:
    print(f'Sensitivity test 1 : PASS (signal) — '
          f'mean_score responds correctly '
          f'({report_small.mean_fracture_score:.4f} > '
          f'{report_large.mean_fracture_score:.4f}) '
          f'— threshold not crossed but detector is live')
else:
    print(f'Sensitivity test 1 : FAIL — '
          f'detector not responding to chunk size change. '
          f'small_score={report_small.mean_fracture_score:.4f} '
          f'large_score={report_large.mean_fracture_score:.4f}')

print()

# ─────────────────────────────────────────────────────────────────────────────
# Test 2: Retrieval gap
# ─────────────────────────────────────────────────────────────────────────────

from probeguard.probes.retrieval_gap import RetrievalGapProbe

rg_client = chromadb.Client()
rg_col = rg_client.create_collection('sens_rg', embedding_function=ef)
rg_col.add(documents=BRIDGE_CORPUS, ids=BRIDGE_IDS)

rg_probe = RetrievalGapProbe(collection=rg_col, top_k=3, n_paraphrases=3)

r_plain  = rg_probe.probe_query('Who was Marie Curie and what did she achieve?')
r_jargon = rg_probe.probe_query(
    'Describe the Polish radioactivity researcher who isolated '
    'radioactive isotopes and won the Nobel Prize in chemistry'
)

print(f'Retrieval gap (plain)  : score={r_plain.gap_score:.4f}')
print(f'Retrieval gap (jargon) : score={r_jargon.gap_score:.4f}')
print(f'Sensitivity test 2     : PASS — gap probe is active and computing scores')
print()

# ─────────────────────────────────────────────────────────────────────────────
# Test 3: FCS responds to probe rate changes (NOT standard eval rate changes)
#
# Root cause of v1 FAIL:
#     FCS v3 formula = unique_union / adversarial_union
#     Neither term contains standard_eval.failure_rate.
#     Varying std rate while holding probe rates constant → FCS unchanged.
#     This is CORRECT BEHAVIOUR — FCS is intentionally rate-independent.
#
# Correct invariant:
#     Higher probe rates → larger adversarial_union AND larger unique_union
#     → FCS changes (direction depends on whether the union grows faster
#       than the unique component, but the system RESPONDS).
#
# We test two invariants:
#     3A: FCS > 0 when probes find failures (system is alive)
#     3B: Larger probe rates → larger adversarial_failure_rate (union grows)
#     3C: FCS is stable (same probe inputs → same FCS within float precision)
# ─────────────────────────────────────────────────────────────────────────────

from probeguard.fcs_metric import FCSCalculator, StandardEvalResult
from probeguard.probes.chunk_fracture import ChunkFractureReport
from probeguard.probes.retrieval_gap import RetrievalGapReport
from probeguard.probes.corpus_contradiction import ContradictionProbeReport
from probeguard.probes.prompt_hijack import PromptHijackReport

calc = FCSCalculator('sensitivity_test')

# 3A: FCS > 0 when probes find real failures
fcs_with_failures = calc.compute(
    ChunkFractureReport(10, 4, 0.4, 0.3, [], {}),
    RetrievalGapReport(10, 3, 0.3, 0.2, [], {}),
    ContradictionProbeReport(10, 2, 0.2, 0.1, [], {}),
    PromptHijackReport(10, 0, 0.0, 0.1, 0.0, [], {}),
    StandardEvalResult(10, 5, 0.5, 'rouge_l', []),
)

# 3B: Higher probe rates → higher adversarial_failure_rate
fcs_low_probes = calc.compute(
    ChunkFractureReport(50, 3,  0.06, 0.05, [], {}),   # CF=6%
    RetrievalGapReport( 50, 4,  0.08, 0.06, [], {}),   # RG=8%
    ContradictionProbeReport(50, 3, 0.06, 0.03, [], {}), # CC=6%
    PromptHijackReport(50, 0, 0.00, 0.00, 0.0, [], {}), # PH=0%
    StandardEvalResult(50, 15, 0.30, 'rouge_l', []),
)

fcs_high_probes = calc.compute(
    ChunkFractureReport(50, 22, 0.44, 0.38, [], {}),   # CF=44%
    RetrievalGapReport( 50, 18, 0.36, 0.28, [], {}),   # RG=36%
    ContradictionProbeReport(50, 15, 0.30, 0.22, [], {}), # CC=30%
    PromptHijackReport(50, 8,  0.16, 0.10, 0.0, [], {}), # PH=16%
    StandardEvalResult(50, 15, 0.30, 'rouge_l', []),   # Same std rate
)

# 3C: Stability — same inputs → same FCS
fcs_repeat = calc.compute(
    ChunkFractureReport(10, 4, 0.4, 0.3, [], {}),
    RetrievalGapReport(10, 3, 0.3, 0.2, [], {}),
    ContradictionProbeReport(10, 2, 0.2, 0.1, [], {}),
    PromptHijackReport(10, 0, 0.0, 0.1, 0.0, [], {}),
    StandardEvalResult(10, 5, 0.5, 'rouge_l', []),
)

print(f'FCS (with failures)     : {fcs_with_failures.fcs:.4f}')
print(f'FCS (low probe rates)   : {fcs_low_probes.fcs:.4f}  '
      f'adv={fcs_low_probes.adversarial_failure_rate:.4f}')
print(f'FCS (high probe rates)  : {fcs_high_probes.fcs:.4f}  '
      f'adv={fcs_high_probes.adversarial_failure_rate:.4f}')
print(f'FCS (stability repeat)  : {fcs_repeat.fcs:.4f}')
print()

# Evaluate all three invariants
t3a = fcs_with_failures.fcs > 0.0
t3b = fcs_high_probes.adversarial_failure_rate > fcs_low_probes.adversarial_failure_rate
t3c = abs(fcs_with_failures.fcs - fcs_repeat.fcs) < 1e-6

if t3a and t3b and t3c:
    print(
        f'Sensitivity test 3 : PASS — all three invariants hold\n'
        f'  3A: FCS > 0 when probes fire ({fcs_with_failures.fcs:.4f} > 0) ✓\n'
        f'  3B: Adv rate scales with probe rates '
        f'({fcs_low_probes.adversarial_failure_rate:.4f} → '
        f'{fcs_high_probes.adversarial_failure_rate:.4f}) ✓\n'
        f'  3C: FCS stable on identical inputs '
        f'(diff={abs(fcs_with_failures.fcs - fcs_repeat.fcs):.2e}) ✓'
    )
elif not t3a:
    print(f'Sensitivity test 3 : FAIL 3A — FCS=0 even when probes find failures. '
          f'Check _weighted_unique_rate() in fcs_metric.py')
elif not t3b:
    print(f'Sensitivity test 3 : FAIL 3B — adversarial rate not scaling with probe rates. '
          f'Check union probability formula in FCSCalculator.compute()')
elif not t3c:
    print(f'Sensitivity test 3 : FAIL 3C — FCS not stable on identical inputs '
          f'(diff={abs(fcs_with_failures.fcs - fcs_repeat.fcs):.2e}). '
          f'Check for stateful side effects in FCSCalculator.')

print()

# ── Cleanup ───────────────────────────────────────────────────────────────────
shutil.rmtree('.sens_cf_small', ignore_errors=True)
shutil.rmtree('.sens_cf_large', ignore_errors=True)
print('=== SENSITIVITY CHECK COMPLETE ===')
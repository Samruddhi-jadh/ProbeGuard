import sys, time
sys.path.insert(0, '.')

from probeguard.experiments.hotpotqa_eval import HotpotQAExperiment

print('=== DRY RUN: HotpotQA synthetic data ===')
t0 = time.time()

# Tiny corpus — just validates the pipeline logic, no API calls
exp = HotpotQAExperiment(
    n_docs=10,
    n_queries=3,
    results_dir='experiments/results/dryrun',
    force_rebuild=True,
)

# Load just the data — do not run the full experiment
docs, ids, pairs = exp.load_data()

print(f'Docs loaded   : {len(docs)}')
print(f'IDs loaded    : {len(ids)}')
print(f'QA pairs      : {len(pairs)}')
print(f'len(docs)==len(ids): {len(docs)==len(ids)}')
print(f'Sample doc    : {docs[0][:80]}...')
print(f'Sample QA     : Q={pairs[0][0][:50]} A={pairs[0][1]}')
print(f'Time          : {time.time()-t0:.2f}s')
print('=== DRY RUN PASS ===')

import sys, time, shutil
sys.path.insert(0, '.')

from probeguard.base_pipeline import BaseRAGPipeline

print('=== LATENCY BENCHMARK ===')
shutil.rmtree('.bench_chroma', ignore_errors=True)

pipeline = BaseRAGPipeline(
    collection_name='bench_test',
    top_k=5,
    persist_directory='.bench_chroma',
)

docs = [
    'Photosynthesis converts sunlight into glucose using chlorophyll.',
    'Mitochondria produce ATP through cellular respiration.',
    'DNA carries genetic information in base pair sequences.',
    'Machine learning uses backpropagation to update weights.',
    'The French Revolution began in 1789 in Paris.',
]
pipeline.ingest(docs, [f'd{i}' for i in range(len(docs))])

queries = [
    'How do plants make food?',
    'What produces energy in cells?',
    'How is genetic information stored?',
]

times = []
for q in queries:
    t0 = time.time()
    r = pipeline.run(q)
    elapsed = time.time() - t0
    times.append(elapsed)
    print(f'  Query: {q[:40]:<40} | {elapsed:.2f}s | {r.answer[:50]}...')

avg = sum(times)/len(times)
print()
print(f'Average latency : {avg:.2f}s per query')
print(f'Estimated time  : {avg * 100:.0f}s for 100 queries')
print(f'Estimated time  : {avg * 20:.0f}s for 20 queries')

if avg < 5:
    print('Latency         : GOOD (< 5s per query)')
elif avg < 15:
    print('Latency         : ACCEPTABLE (5-15s per query)')
else:
    print('Latency         : SLOW (> 15s) — use --n-queries 10 for experiments')

shutil.rmtree('.bench_chroma', ignore_errors=True)

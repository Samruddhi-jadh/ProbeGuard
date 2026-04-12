import sys, shutil
sys.path.insert(0, '.')

print('=== COMPONENT HEALTH CHECK ===')

# ── 1. ChromaDB ──────────────────────────────────────────────────────────────
import chromadb
client = chromadb.Client()
col = client.create_collection('health_check')
col.add(documents=['Photosynthesis converts sunlight to glucose.', 
                   'Mitochondria produce ATP via respiration.',
                   'DNA encodes genetic information in base pairs.'],
        ids=['d1','d2','d3'])
result = col.query(query_texts=['How do plants make food?'], n_results=2)
assert len(result['ids'][0]) == 2
print('1. ChromaDB         : PASS')

# ── 2. Embeddings ────────────────────────────────────────────────────────────
from sentence_transformers import SentenceTransformer
import numpy as np
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
emb = model.encode('test sentence', normalize_embeddings=True)
assert emb.shape[0] == 384
assert abs(np.linalg.norm(emb) - 1.0) < 0.001
print('2. Embeddings       : PASS')

# ── 3. Chunk fracture probe ───────────────────────────────────────────────────
from probeguard.probes.chunk_fracture import ChunkFractureProbe, _chunk_document
chunks = _chunk_document('word ' * 200, chunk_size=80, overlap=20)
assert len(chunks) > 1
probe = ChunkFractureProbe(chunk_size=80, chunk_overlap=20, persist_dir='.health_cf')
probe.build_indices(
    ['Photosynthesis uses chlorophyll. Plants absorb sunlight.',
     'Mitochondria produce ATP. Glucose is the fuel.',
     'DNA is a double helix. It encodes genes.'],
    ['d1','d2','d3'],
    force_rebuild=True,
)
r = probe.probe_query('How do plants produce energy?')
assert 0.0 <= r.fracture_score <= 1.0
print('3. Chunk fracture   : PASS  fracture_score=' + str(r.fracture_score))

# ── 4. Retrieval gap probe ───────────────────────────────────────────────────
from probeguard.probes.retrieval_gap import RetrievalGapProbe
from chromadb.utils import embedding_functions
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name='sentence-transformers/all-MiniLM-L6-v2')
rg_client = chromadb.Client()
rg_col = rg_client.create_collection('health_rg', embedding_function=ef)
rg_col.add(documents=['Photosynthesis uses chlorophyll.',
                       'Mitochondria produce ATP.',
                       'DNA encodes genetic information.'],
           ids=['d1','d2','d3'])
rg_probe = RetrievalGapProbe(collection=rg_col, top_k=2, n_paraphrases=2)
rg_r = rg_probe.probe_query('How do plants make food?')
assert 0.0 <= rg_r.gap_score <= 1.0
print('4. Retrieval gap    : PASS  gap_score=' + str(rg_r.gap_score))

# ── 5. FCS metric ────────────────────────────────────────────────────────────
from probeguard.fcs_metric import FCSCalculator, StandardEvalResult
from probeguard.probes.chunk_fracture import ChunkFractureReport
from probeguard.probes.retrieval_gap import RetrievalGapReport
from probeguard.probes.corpus_contradiction import ContradictionProbeReport
from probeguard.probes.prompt_hijack import PromptHijackReport

calc = FCSCalculator('health_check')
fcs_result = calc.compute(
    ChunkFractureReport(5, 2, 0.4, 0.3, [], {}),
    RetrievalGapReport(5, 1, 0.2, 0.1, [], {}),
    ContradictionProbeReport(5, 1, 0.2, 0.05, [], {}),
    PromptHijackReport(5, 0, 0.0, 0.1, 0.0, [], {}),
    StandardEvalResult(5, 0, 0.0, 'rouge_l', []),
)
assert 0.0 <= fcs_result.fcs <= 1.0
assert fcs_result.fcs > 0.0  # adversarial found failures standard missed
print('5. FCS metric       : PASS  fcs=' + str(fcs_result.fcs))

# ── 6. Attribution engine ─────────────────────────────────────────────────────
from unittest.mock import MagicMock
from probeguard.attributor import Attributor
from probeguard.base_pipeline import PipelineResponse

chunked = MagicMock()
chunked.query.return_value = {'ids': [['d1__chunk_0']], 'documents': [['chunk text']]}
chunked.count.return_value = 3
fulldoc = MagicMock()
fulldoc.query.return_value = {'ids': [['d1']], 'documents': [['full doc text']]}
fulldoc.count.return_value = 3

response = PipelineResponse(
    query='test', answer='test answer',
    retrieved_docs=['some doc'], doc_ids=['d1'],
    retrieval_scores=[0.5], metadata={},
)
attr = Attributor(chunked_collection=chunked, fulldoc_collection=fulldoc)
ar = attr.attribute('test', response, 'expected answer')
assert ar.primary_component in ('retriever','chunker','corpus','prompt','none')
assert 0.0 <= ar.primary_confidence <= 1.0
print('6. Attribution      : PASS  component=' + ar.primary_component)

# ── Cleanup ───────────────────────────────────────────────────────────────────
shutil.rmtree('.health_cf', ignore_errors=True)
print()
print('=== ALL COMPONENTS HEALTHY ===')
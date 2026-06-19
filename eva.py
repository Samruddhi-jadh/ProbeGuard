from rag import ProductionRAGPipeline
from probeguard import ProbeGuard

# Documents
docs = [
    "Value at Risk is maximum potential loss at confidence level",
    "MiFID II regulates financial markets and trade reporting",
    "Repo agreement means borrowing cash with securities repurchase"
]
ids = ["1", "2", "3"]

# Initialize pipeline and ProbeGuard
pipeline = ProductionRAGPipeline()
pg = ProbeGuard(pipeline)

# ✅ Ingest into ProbeGuard (not pipeline directly)
pg.ingest(docs, ids)

# Evaluation queries
evaluation_data = [
    ("What is Value at Risk?", "maximum potential loss"),
    ("What is MiFID II?", "trade reporting"),
    ("What is repo agreement?", "borrow cash")
]

queries = [q for q, _ in evaluation_data]

# Run evaluation
report = pg.evaluate(queries)
print(report.summary())
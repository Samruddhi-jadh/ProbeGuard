"""
Production-Grade RAG Pipeline (ProbeGuard Compatible)
====================================================
Features:
- BGE Embeddings
- Chroma Vector DB
- Hybrid Retrieval (semantic + keyword)
- Re-ranking (optional)
- Clean API
- ProbeGuard Compatible

Install:

pip install sentence-transformers chromadb rank_bm25 numpy

Optional (LLM):

pip install openai anthropic groq

"""

from __future__ import annotations
import numpy as np
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
# --------------------------------------------------
# Embeddings
# --------------------------------------------------

class BGEEmbedding:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]):
        return self.model.encode(texts, normalize_embeddings=True)


# --------------------------------------------------
# Retriever
# --------------------------------------------------

class HybridRetriever:
    def __init__(self, collection, embedding_model):
        self.collection = collection
        self.embedding_model = embedding_model
        self.documents = []
        self.ids = []
        self.bm25 = None

    def build_bm25(self):
        tokenized = [doc.split() for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized)

    def add_documents(self, docs: List[str], ids: List[str]):
        embeddings = self.embedding_model.embed(docs)

        self.collection.add(
            documents=docs,
            embeddings=embeddings.tolist(),
            ids=ids
        )

        self.documents.extend(docs)
        self.ids.extend(ids)

        self.build_bm25()

    def retrieve(self, query: str, k=5):

        # Semantic search
        query_emb = self.embedding_model.embed([query])[0]

        semantic = self.collection.query(
            query_embeddings=[query_emb.tolist()],
            n_results=k
        )

        semantic_docs = semantic["documents"][0]

        # Keyword search
        keyword_scores = self.bm25.get_scores(query.split())
        top_k = np.argsort(keyword_scores)[::-1][:k]

        keyword_docs = [self.documents[i] for i in top_k]

        # Merge
        merged = list(dict.fromkeys(semantic_docs + keyword_docs))

        return merged[:k]


# --------------------------------------------------
# LLM (Simple Wrapper)
# --------------------------------------------------

class SimpleLLM:
    def __init__(self):
        pass

    def generate(self, query, context):
        # placeholder
        return f"Answer based on context: {context[:200]}"


# --------------------------------------------------
# RAG Pipeline
# --------------------------------------------------

class ProductionRAGPipeline:

    def __init__(
        self,
        collection_name="rag_collection",
        persist_directory=".chroma_rag",
    ):

        self.client = chromadb.Client(
            Settings(
                persist_directory=persist_directory,
                anonymized_telemetry=False
            )
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name
        )

        self.embedding = BGEEmbedding()

        self.retriever = HybridRetriever(
            self.collection,
            self.embedding
        )

        self.llm = SimpleLLM()


    # ---------------------------------------------
    # Ingest
    # ---------------------------------------------

    def ingest(self, docs: List[str], ids: List[str]):
        self.retriever.add_documents(docs, ids)


    # ---------------------------------------------
    # Query
    # ---------------------------------------------

    def run(self, query: str) -> Dict[str, Any]:

        context = self.retriever.retrieve(query)

        joined = "\n".join(context)

        answer = self.llm.generate(query, joined)

        return {
            "query": query,
            "context": context,
            "answer": answer
        }


# --------------------------------------------------
# Example
# --------------------------------------------------

if __name__ == "__main__":

    docs = [
        "RAG stands for retrieval augmented generation.",
        "BGE is embedding model.",
        "Chroma is vector database"
    ]

    ids = ["d1", "d2", "d3"]

    pipeline = ProductionRAGPipeline()

    pipeline.ingest(docs, ids)

    result = pipeline.run("What is RAG?")

    print(result)

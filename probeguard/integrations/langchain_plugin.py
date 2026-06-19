"""
LangChain Plugin — ProbeGuard Phase 4

Wraps any LangChain retrieval chain so ProbeGuard can probe it.
Supports: ConversationalRetrievalChain, RetrievalQA, custom chains.

Usage:
    from langchain_community.vectorstores import Chroma
    from langchain.chains import RetrievalQA
    from langchain_groq import ChatGroq

    from probeguard.integrations import LangChainProbeGuard

    # Your existing LangChain setup
    vectorstore = Chroma(...)
    chain = RetrievalQA.from_chain_type(
        llm=ChatGroq(model="llama-3.1-8b-instant"),
        retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    )

    # Wrap with ProbeGuard — zero changes to your chain
    pg = LangChainProbeGuard(
        chain=chain,
        vectorstore=vectorstore,
        pipeline_id="my_langchain_rag_v1",
    )
    pg.ingest(documents, doc_ids)
    report = pg.evaluate(queries)
    print(report.summary())
"""

import logging
from typing import Optional, Any

from probeguard.base_pipeline import BaseRAGPipeline, PipelineResponse
from probeguard.core import ProbeGuard, EvaluationReport
from probeguard.attributor import AttributionResult
from probeguard.fcs_metric import StandardEvalResult
from probeguard.config import CONFIG

logger = logging.getLogger(__name__)


class _LangChainPipelineAdapter(BaseRAGPipeline):
    """
    Adapter that wraps a LangChain chain as a BaseRAGPipeline.
    ProbeGuard internally uses BaseRAGPipeline — this adapter makes
    any LangChain chain compatible.
    """

    def __init__(self, chain: Any, vectorstore: Any, top_k: int = 5):
        """
        Args:
            chain: Any LangChain chain with .invoke() or .run()
            vectorstore: LangChain VectorStore (Chroma, FAISS, Qdrant, etc.)
            top_k: Number of documents to retrieve
        """
        self.chain = chain
        self.langchain_vectorstore = vectorstore
        self.top_k = top_k

        # Build a ChromaDB collection backed by the same data
        # so ProbeGuard probes can run
        import chromadb
        from chromadb.utils import embedding_functions

        self._chroma_client = chromadb.PersistentClient(
            path=".probeguard_langchain"
        )
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=CONFIG.embedding_model
        )
        self.collection = self._chroma_client.get_or_create_collection(
            name="langchain_adapter",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )
        self._groq_client = None

        logger.info("LangChainPipelineAdapter initialised.")

    def ingest(
        self,
        documents: list[str],
        doc_ids: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> int:
        """Ingest into ProbeGuard's internal ChromaDB for probe indices."""
        if metadatas is None:
            metadatas = [{"source": did} for did in doc_ids]
        self.collection.upsert(
            documents=documents,
            ids=doc_ids,
            metadatas=metadatas,
        )
        logger.info(f"Adapter ingested {len(documents)} docs into probe index.")
        return len(documents)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> Any:
        """Retrieve using LangChain vectorstore."""
        k = top_k or self.top_k
        docs = self.langchain_vectorstore.similarity_search(query, k=k)
        return docs

    def run(self, query: str) -> PipelineResponse:
        """
        Run the LangChain chain and wrap response as PipelineResponse.
        Supports .invoke() (modern) and .run() (legacy).
        """
        # Retrieve docs for ProbeGuard attribution
        lc_docs = self.retrieve(query)
        retrieved_texts = [d.page_content for d in lc_docs]
        retrieved_ids = [
            d.metadata.get("id", f"lc_doc_{i}")
            for i, d in enumerate(lc_docs)
        ]

        # Run the chain
        try:
            if hasattr(self.chain, "invoke"):
                result = self.chain.invoke({"query": query})
                answer = result.get("result", result.get("answer", str(result)))
            else:
                answer = self.chain.run(query)
        except Exception as e:
            logger.error(f"LangChain chain failed: {e}")
            answer = f"Error: {e}"

        return PipelineResponse(
            query=query,
            answer=answer,
            retrieved_docs=retrieved_texts,
            doc_ids=retrieved_ids,
            retrieval_scores=[0.0] * len(retrieved_texts),
            metadata={"framework": "langchain", "chain_type": type(self.chain).__name__},
        )

    def document_count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self._chroma_client.delete_collection("langchain_adapter")
        self.collection = self._chroma_client.get_or_create_collection(
            name="langchain_adapter",
            embedding_function=self.ef,
        )


class LangChainProbeGuard:
    """
    ProbeGuard integration for LangChain pipelines.

    Provides the same .ingest() / .evaluate() / .diagnose() API as
    the base ProbeGuard class, but wraps your existing LangChain chain.

    No changes required to your chain — drop in and evaluate.
    """

    def __init__(
        self,
        chain: Any,
        vectorstore: Any,
        pipeline_id: str = "langchain_pipeline",
        persist_dir: str = ".probeguard_lc_cache",
        top_k: int = 5,
        use_llm_judge: bool = False,
    ):
        self._adapter = _LangChainPipelineAdapter(chain, vectorstore, top_k)
        self._pg = ProbeGuard(
            pipeline=self._adapter,
            pipeline_id=pipeline_id,
            persist_dir=persist_dir,
            use_llm_judge=use_llm_judge,
        )
        self.pipeline_id = pipeline_id
        logger.info(f"LangChainProbeGuard ready: pipeline_id='{pipeline_id}'")

    def ingest(
        self,
        documents: list[str],
        doc_ids: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> "LangChainProbeGuard":
        self._pg.ingest(documents, doc_ids, metadatas)
        return self

    def evaluate(
        self,
        queries: list[str],
        query_answer_pairs: Optional[list[tuple[str, str]]] = None,
        standard_eval: Optional[StandardEvalResult] = None,
        run_attribution: bool = True,
        force_rebuild: bool = False,
    ) -> EvaluationReport:
        return self._pg.evaluate(
            queries=queries,
            query_answer_pairs=query_answer_pairs,
            standard_eval=standard_eval,
            run_attribution=run_attribution,
            force_rebuild=force_rebuild,
        )

    def diagnose(
        self,
        query: str,
        expected_answer: Optional[str] = None,
    ) -> AttributionResult:
        return self._pg.diagnose(query, expected_answer)
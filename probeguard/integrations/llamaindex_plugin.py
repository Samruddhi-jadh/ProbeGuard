"""
LlamaIndex Plugin — ProbeGuard Phase 4

Wraps any LlamaIndex QueryEngine so ProbeGuard can probe it.
Supports: VectorStoreIndex, SimpleDirectoryReader pipelines,
          custom QueryEngines.

Usage:
    from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
    from probeguard.integrations import LlamaIndexProbeGuard

    # Your existing LlamaIndex setup
    documents = SimpleDirectoryReader("./data").load_data()
    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine(similarity_top_k=5)

    # Wrap with ProbeGuard
    pg = LlamaIndexProbeGuard(
        query_engine=query_engine,
        pipeline_id="my_llamaindex_rag_v1",
    )
    pg.ingest_from_index(index)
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


class _LlamaIndexPipelineAdapter(BaseRAGPipeline):
    """
    Adapter that wraps a LlamaIndex QueryEngine as a BaseRAGPipeline.
    """

    def __init__(self, query_engine: Any, top_k: int = 5):
        self.query_engine = query_engine
        self.top_k = top_k

        import chromadb
        from chromadb.utils import embedding_functions

        self._chroma_client = chromadb.PersistentClient(
            path=".probeguard_llamaindex"
        )
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=CONFIG.embedding_model
        )
        self.collection = self._chroma_client.get_or_create_collection(
            name="llamaindex_adapter",
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("LlamaIndexPipelineAdapter initialised.")

    def ingest(
        self,
        documents: list[str],
        doc_ids: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> int:
        if metadatas is None:
            metadatas = [{"source": did} for did in doc_ids]
        self.collection.upsert(
            documents=documents,
            ids=doc_ids,
            metadatas=metadatas,
        )
        logger.info(f"LlamaIndex adapter ingested {len(documents)} docs.")
        return len(documents)

    def ingest_from_index(self, index: Any) -> int:
        """
        Extract documents directly from a LlamaIndex VectorStoreIndex.
        Avoids requiring the user to pass raw text separately.
        """
        try:
            docs = []
            ids = []
            for i, (node_id, node) in enumerate(
                index.docstore.docs.items()
            ):
                text = getattr(node, "text", str(node))
                docs.append(text)
                ids.append(str(node_id))

            if docs:
                return self.ingest(docs, ids)
            logger.warning("No documents extracted from LlamaIndex index.")
            return 0
        except Exception as e:
            logger.error(f"ingest_from_index failed: {e}")
            return 0

    def run(self, query: str) -> PipelineResponse:
        """
        Run LlamaIndex query engine and wrap as PipelineResponse.
        Extracts source nodes for attribution.
        """
        try:
            response = self.query_engine.query(query)
            answer = str(response)

            # Extract source nodes if available
            retrieved_texts = []
            retrieved_ids = []
            if hasattr(response, "source_nodes"):
                for i, node in enumerate(response.source_nodes):
                    text = getattr(node.node, "text", "")
                    node_id = getattr(node.node, "node_id", f"node_{i}")
                    retrieved_texts.append(text[:512])
                    retrieved_ids.append(str(node_id))

            return PipelineResponse(
                query=query,
                answer=answer,
                retrieved_docs=retrieved_texts,
                doc_ids=retrieved_ids,
                retrieval_scores=[
                    getattr(n, "score", 0.0)
                    for n in getattr(response, "source_nodes", [])
                ],
                metadata={
                    "framework": "llamaindex",
                    "engine_type": type(self.query_engine).__name__,
                },
            )
        except Exception as e:
            logger.error(f"LlamaIndex query failed: {e}")
            return PipelineResponse(
                query=query,
                answer=f"Error: {e}",
                retrieved_docs=[],
                doc_ids=[],
                retrieval_scores=[],
                metadata={"framework": "llamaindex", "error": str(e)},
            )

    def document_count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self._chroma_client.delete_collection("llamaindex_adapter")
        self.collection = self._chroma_client.get_or_create_collection(
            name="llamaindex_adapter",
            embedding_function=self.ef,
        )


class LlamaIndexProbeGuard:
    """
    ProbeGuard integration for LlamaIndex pipelines.

    Drop-in wrapper — zero changes to your QueryEngine.
    """

    def __init__(
        self,
        query_engine: Any,
        pipeline_id: str = "llamaindex_pipeline",
        persist_dir: str = ".probeguard_li_cache",
        top_k: int = 5,
        use_llm_judge: bool = False,
    ):
        self._adapter = _LlamaIndexPipelineAdapter(query_engine, top_k)
        self._pg = ProbeGuard(
            pipeline=self._adapter,
            pipeline_id=pipeline_id,
            persist_dir=persist_dir,
            use_llm_judge=use_llm_judge,
        )
        self.pipeline_id = pipeline_id
        logger.info(f"LlamaIndexProbeGuard ready: pipeline_id='{pipeline_id}'")

    def ingest(
        self,
        documents: list[str],
        doc_ids: list[str],
    ) -> "LlamaIndexProbeGuard":
        self._pg.ingest(documents, doc_ids)
        return self

    def ingest_from_index(self, index: Any) -> "LlamaIndexProbeGuard":
        """Convenience: extract and ingest directly from LlamaIndex index."""
        count = self._adapter.ingest_from_index(index)
        self._pg._documents = []
        self._pg._doc_ids = []
        self._pg._ingested = count > 0
        logger.info(f"Ingested {count} docs from LlamaIndex index.")
        return self

    def evaluate(
        self,
        queries: list[str],
        query_answer_pairs: Optional[list[tuple[str, str]]] = None,
        standard_eval: Optional[StandardEvalResult] = None,
        run_attribution: bool = True,
    ) -> EvaluationReport:
        return self._pg.evaluate(
            queries=queries,
            query_answer_pairs=query_answer_pairs,
            standard_eval=standard_eval,
            run_attribution=run_attribution,
        )

    def diagnose(
        self,
        query: str,
        expected_answer: Optional[str] = None,
    ) -> AttributionResult:
        return self._pg.diagnose(query, expected_answer)
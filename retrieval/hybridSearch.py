import os
from dataclasses import dataclass

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


@dataclass
class SearchResult:
    chunk_id: str
    context_header: str
    metadata: dict


class HybridSearch:
    def __init__(self, dense_model_name="BAAI/bge-large-en-v1.5", sparse_model_name="Qdrant/bm25"):
        self.dense_model = SentenceTransformer(dense_model_name, device=os.getenv("EMBEDDING_DEVICE", "cpu"))
        self.sparse_model = SparseTextEmbedding(sparse_model_name)
        self.client = QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"),
                                   port=int(os.getenv("QDRANT_PORT", "6333")), timeout=30)
        self.collection_name = os.getenv("QDRANT_COLLECTION", "contracts")

    def hybrid_search_with_rrf(self, query, filters=None, limit=20):
        dense = self.dense_model.encode(query, normalize_embeddings=True).tolist()
        sparse = next(iter(self.sparse_model.query_embed(query)))
        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=limit, filter=filters),
                models.Prefetch(query=models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
                                using="sparse", limit=limit, filter=filters),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit, with_payload=True, with_vectors=False,
        )
        return [SearchResult(str(p.id), (p.payload or {}).get("context_header", ""), p.payload or {})
                for p in results.points if (p.payload or {}).get("text", "").strip()]

import hashlib
import os

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


class QdrantStore:
    def __init__(self, dense_model_name="BAAI/bge-large-en-v1.5", sparse_model_name="Qdrant/bm25"):
        self.dense_model = SentenceTransformer(dense_model_name, device=os.getenv("EMBEDDING_DEVICE", "cpu"))
        self.sparse_model = SparseTextEmbedding(sparse_model_name)
        self.client = QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"),
                                   port=int(os.getenv("QDRANT_PORT", "6333")), timeout=60)
        self.collection_name = os.getenv("QDRANT_COLLECTION", "contracts")
        self.creat_collection()

    def creat_collection(self):
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(collection_name=self.collection_name,
                vectors_config={"dense": models.VectorParams(
                    size=self.dense_model.get_sentence_embedding_dimension(), distance=models.Distance.COSINE)},
                sparse_vectors_config={"sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF, index=models.SparseIndexParams(on_disk=False))})
        # Existing collections remain compatible; no destructive recreation.
        self.client.create_payload_index(self.collection_name, "source_file", models.PayloadSchemaType.KEYWORD, wait=True)

    @staticmethod
    def generate_doc_id(source, content, page=None, start_index=None):
        identity = f"{source}:{page}:{start_index}:{content}"
        return hashlib.sha256(identity.encode()).hexdigest()[:32]

    def embedde_chunks_and_store(self, chunks, batch_size=32):
        count = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            texts = [c.page_content for c in batch]
            dense = self.dense_model.encode(texts, normalize_embeddings=True, batch_size=16)
            sparse = list(self.sparse_model.embed(texts))
            points = [models.PointStruct(
                id=self.generate_doc_id(c.metadata["source_file"], c.page_content,
                                        c.metadata.get("page"), c.metadata.get("start_index")),
                vector={"dense": d.tolist(), "sparse": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())},
                payload={**c.metadata, "text": c.page_content})
                for c, d, s in zip(batch, dense, sparse)]
            self.client.upsert(self.collection_name, points, wait=True)
            count += len(points)
        return count

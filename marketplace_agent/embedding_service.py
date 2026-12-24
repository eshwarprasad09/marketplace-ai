
from sentence_transformers import SentenceTransformer


class EmbeddingService:

    def __init__(self):
        # Load the same embedding model used by the Qdrant dataset.
        self.model = SentenceTransformer(
            "intfloat/multilingual-e5-small"
        )

    def generate_query_embedding(self, query: str) -> list[float]:

        # E5 models use the query prefix for search queries.
        query = f"query: {query}"

        # Convert the query into a normalized 384-dimensional vector.
        embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        # Convert NumPy output into a regular Python list.
        return embedding.tolist()

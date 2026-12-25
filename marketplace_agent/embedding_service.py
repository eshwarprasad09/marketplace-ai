from sentence_transformers import SentenceTransformer


class EmbeddingService:

    def __init__(self):

        # Load the embedding model once.
        # This model generates 384-dimensional vectors.
        self.model = SentenceTransformer(
            "intfloat/multilingual-e5-small"
        )

    def generate_query_embedding(self, query: str) -> list[float]:

        # Prefix user questions with query: for E5.
        text = f"query: {query}"

        # Generate a normalized embedding.
        embedding = self.model.encode(
            text,
            normalize_embeddings=True
        )

        return embedding.tolist()

    def generate_document_embedding(self, text: str) -> list[float]:

        # Prefix document content with passage: for E5.
        document = f"passage: {text}"

        # Generate a normalized embedding.
        embedding = self.model.encode(
            document,
            normalize_embeddings=True
        )

        return embedding.tolist()

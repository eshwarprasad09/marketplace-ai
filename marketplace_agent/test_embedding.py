
from marketplace_agent.embedding_service import EmbeddingService

# Initialize the embedding service.
embedding_service = EmbeddingService()

# Prepare a sample search query.
query = "How does Qdrant store documents?"

# Generate its embedding.
embedding = embedding_service.generate_query_embedding(query)

# Verify the generated vector.
print("Dimensions:", len(embedding))
print("First five values:", embedding[:5])

from qdrant_client import QdrantClient
from marketplace_agent.embedding_service import EmbeddingService


# Connect to our local Qdrant server.
qdrant_client = QdrantClient(
    url="http://localhost:6333"
)

# Specify the existing collection.
COLLECTION_NAME = "qdrant-test-data"

# Initialize the embedding service.
embedding_service = EmbeddingService()


def search_knowledge(query: str) -> dict:
    """
    Search the Qdrant knowledge base using semantic similarity.

    Args:
        query: Natural-language question from the user.

    Returns:
        Relevant document chunks with their metadata.
    """

    print("Searching knowledge base for query:", query)

    # Step 1: Convert the user's question into a 384-dimensional vector.
    query_vector = embedding_service.generate_query_embedding(query)

    # Step 2: Search Qdrant using the existing named vector "dense".
    search_response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        using="dense",
        query=query_vector,
        limit=5,
        with_payload=True
    )

    # Step 3: Extract relevant document information.
    results = []

    for point in search_response.points:

        # Read the document metadata stored in Qdrant.
        payload = point.payload or {}

        # Build a clean result for the AI agent.
        results.append({
            "score": point.score,
            "title": payload.get("title"),
            "section": payload.get("section"),
            "url": payload.get("url"),
            "text": payload.get("text")
        })

    # Step 4: Return the retrieved documents.
    return {
        "query": query,
        "total_results": len(results),
        "results": results
    }
from qdrant_client import models
from marketplace_agent.qdrant_connection import client as qdrant_client
from marketplace_agent.embedding_service import EmbeddingService

# Search the new marketplace collection.
COLLECTION_NAME = "marketplace_knowledge"

# Initialize the embedding service.
embedding_service = EmbeddingService()


def search_knowledge(query: str, user_id: str) -> dict:

    # Step 1: Convert the user's question into an embedding.
    query_vector = embedding_service.generate_query_embedding(query)

    # Step 2: Search only documents belonging to this user.
    search_response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        using="dense",
        query=query_vector,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="user_id",
                    match=models.MatchValue(value=user_id)
                )
            ]
        ),
        limit=5,
        with_payload=True
    )

    # Step 3: Extract matching document chunks.
    results = []

    for point in search_response.points:

        payload = point.payload or {}

        results.append({
            "score": point.score,
            "file_id": payload.get("file_id"),
            "filename": payload.get("filename"),
            "chunk_index": payload.get("chunk_index"),
            "text": payload.get("text")
        })

    # Step 4: Return the search results.
    return {
        "query": query,
        "total_results": len(results),
        "results": results
    }

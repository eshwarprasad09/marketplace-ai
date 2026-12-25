
from qdrant_client import QdrantClient, models


# Connect to the local Qdrant server.
client = QdrantClient(
    url="http://localhost:6333"
)

# Existing test collection. Keep it unchanged.
TEST_COLLECTION = "qdrant-test-data"

# Collection for marketplace documents.
MARKETPLACE_COLLECTION = "marketplace_knowledge"

# Embedding dimension of multilingual-e5-small.
VECTOR_SIZE = 384


def create_marketplace_collection():

    # Avoid recreating an existing collection.
    if client.collection_exists(
        collection_name=MARKETPLACE_COLLECTION
    ):
        print("Marketplace collection already exists.")
    else:

        # Create a named vector called dense.
        client.create_collection(
            collection_name=MARKETPLACE_COLLECTION,
            vectors_config={
                "dense": models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE
                )
            }
        )

        print("Marketplace collection created.")

    # Create an index for user_id so user-specific
    # searches can filter efficiently.
    client.create_payload_index(
        collection_name=MARKETPLACE_COLLECTION,
        field_name="user_id",
        field_schema=models.PayloadSchemaType.KEYWORD
    )

    # Create an index for file_id to support file-level operations.
    client.create_payload_index(
        collection_name=MARKETPLACE_COLLECTION,
        field_name="file_id",
        field_schema=models.PayloadSchemaType.KEYWORD
    )


if __name__ == "__main__":

    # Initialize the marketplace collection.
    create_marketplace_collection()

    # Display collection information.
    info = client.get_collection(
        collection_name=MARKETPLACE_COLLECTION
    )

    print("Collection:", MARKETPLACE_COLLECTION)
    print("Points:", info.points_count)
    print("Vector configuration:", info.config.params.vectors)

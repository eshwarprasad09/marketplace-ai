from qdrant_client import QdrantClient

# Connect to the local Qdrant server.
client = QdrantClient(
    url="http://localhost:6333"
)

# Identify the collection we want to use.
collection_name = "qdrant-test-data"

# Retrieve collection information.
collection_info = client.get_collection(
    collection_name=collection_name
)

# Print the number of stored points.
print("Points:", collection_info.points_count)

# Print vector configuration.
print("Vector configuration:", collection_info.config.params.vectors)

# Verify that Qdrant is accessible.
print("Qdrant connection successful!")
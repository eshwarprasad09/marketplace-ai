
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from qdrant_client import models

from marketplace_agent.qdrant_connection import (
    client as qdrant_client,
    MARKETPLACE_COLLECTION,
    create_marketplace_collection
)

from marketplace_agent.embedding_service import EmbeddingService
from marketplace_agent.pdf_processor import extract_pdf_text


# Initialize the embedding service.
embedding_service = EmbeddingService()

# Configure chunking.
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def split_into_chunks(text: str) -> list[str]:

    # Store extracted text chunks.
    chunks = []

    # Start reading from the beginning.
    start = 0

    while start < len(text):

        # Calculate the end position of this chunk.
        end = start + CHUNK_SIZE

        # Extract the current text chunk.
        chunk = text[start:end].strip()

        # Ignore empty chunks.
        if chunk:
            chunks.append(chunk)

        # Move forward while preserving overlap.
        start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


def extract_document_text(file_path: Path) -> str:

    # Identify the uploaded file format.
    extension = file_path.suffix.lower()

    # Extract text from a TXT document.
    if extension == ".txt":
        return file_path.read_text(encoding="utf-8")

    # Extract text from a PDF document.
    elif extension == ".pdf":
        return extract_pdf_text(file_path)

    # Reject unsupported document formats.
    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )


def upload_document(
    file_path: Path,
    file_id: str,
    user_id: str,
    filename: str
) -> int:

    # Ensure the Qdrant collection exists.
    create_marketplace_collection()

    # Step 1: Extract text from the uploaded document.
    text = extract_document_text(file_path)

    if not text.strip():
        raise ValueError(
            "No extractable text found in the uploaded document. "
            "It may be a scanned PDF requiring OCR."
        )

    # Step 2: Split extracted text into chunks.
    chunks = split_into_chunks(text)

    # Prepare Qdrant points.
    points = []

    # Step 3: Generate embeddings for every chunk.
    for index, chunk in enumerate(chunks):

        # Convert document text into a 384-dimensional vector.
        vector = embedding_service.generate_document_embedding(
            chunk
        )

        # Generate a deterministic point ID.
        point_id = str(
            uuid5(
                NAMESPACE_URL,
                f"{file_id}:{index}"
            )
        )

        # Create a Qdrant point.
        point = models.PointStruct(
            id=point_id,

            vector={
                "dense": vector
            },

            payload={
                "user_id": user_id,
                "file_id": file_id,
                "filename": filename,
                "chunk_index": index,
                "text": chunk,
                "content_type": (
                    "application/pdf"
                    if file_path.suffix.lower() == ".pdf"
                    else "text/plain"
                )
            }
        )

        points.append(point)

    # Step 4: Insert document chunks into Qdrant.
    qdrant_client.upsert(
        collection_name=MARKETPLACE_COLLECTION,
        points=points,
        wait=True
    )

    # Return the number of inserted chunks.
    return len(points)

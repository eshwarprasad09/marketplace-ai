
from pathlib import Path
from uuid import uuid4

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException
)

from marketplace_agent.ingestion import upload_document


# --------------------------------------------------
# 1. Application configuration
# --------------------------------------------------

app = FastAPI(
    title="Marketplace AI File Upload API",
    description="Upload documents and index their content in Qdrant.",
    version="1.0.0"
)

# Directory for storing original uploaded files.
UPLOAD_DIRECTORY = Path("uploads")

# Create the directory if it doesn't exist.
UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)

# Maximum allowed file size: 20 MB.
MAX_FILE_SIZE = 20 * 1024 * 1024

# Maximum size of each read operation: 1 MB.
UPLOAD_CHUNK_SIZE = 1024 * 1024


# --------------------------------------------------
# 2. File upload endpoint
# --------------------------------------------------

@app.post("/api/v1/knowledge/upload")
async def upload_file(
    file: UploadFile = File(...),
    user_id: str = Form(...)
):

    # Validate that a filename was provided.
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    # Validate the user ID.
    if not user_id.strip():
        raise HTTPException(
            status_code=400,
            detail="User ID is required."
        )

    # Generate a unique identifier for this uploaded file.
    file_id = str(uuid4())

    # Extract only the filename, avoiding user-supplied paths.
    original_filename = Path(file.filename).name

    # Determine the file extension.
    extension = Path(original_filename).suffix.lower()

    # Generate a unique storage path.
    file_path = UPLOAD_DIRECTORY / f"{file_id}{extension}"

    # Track the total uploaded file size.
    total_size = 0

    # Default processing information.
    status = "stored_only"
    chunks_inserted = 0

    try:

        # --------------------------------------------------
        # 3. Save the uploaded file
        # --------------------------------------------------

        # Open the destination file in binary write mode.
        with file_path.open("wb") as destination:

            # Read the file in smaller chunks.
            while chunk := await file.read(UPLOAD_CHUNK_SIZE):

                # Update the uploaded file size.
                total_size += len(chunk)

                # Reject files exceeding the configured limit.
                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Maximum file size is 20 MB."
                    )

                # Save the current chunk to disk.
                destination.write(chunk)

        # Reject empty files.
        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # --------------------------------------------------
        # 4. Process and index supported file formats
        # --------------------------------------------------

        if extension in [".txt", ".pdf"]:

            chunks_inserted = upload_document(
                file_path=file_path,
                file_id=file_id,
                user_id=user_id,
                filename=original_filename
            )

            status = "indexed"

        else:
            status = "stored_only"

        # --------------------------------------------------
        # 5. Return the upload result
        # --------------------------------------------------

        return {
            "file_id": file_id,
            "user_id": user_id,
            "filename": original_filename,
            "file_size": total_size,
            "file_type": extension,
            "chunks_inserted": chunks_inserted,
            "status": status,
            "message": (
                "File uploaded and indexed successfully."
                if status == "indexed"
                else "File uploaded successfully. "
                     "Content extraction is not yet supported."
            )
        }

    except HTTPException:

        # Delete the uploaded file if validation fails.
        file_path.unlink(missing_ok=True)

        # Preserve the original HTTP error.
        raise

    except Exception as error:

        # Delete the uploaded file if ingestion fails.
        file_path.unlink(missing_ok=True)

        # Return a generic error without exposing internal details.
        raise HTTPException(
            status_code=500,
            detail="File upload or processing failed."
        ) from error

    finally:

        # Always close the uploaded file.
        await file.close()


# --------------------------------------------------
# 6. Health-check endpoint
# --------------------------------------------------

@app.get("/health")
async def health_check():

    return {
        "status": "UP",
        "service": "Marketplace AI File Upload API"
    }

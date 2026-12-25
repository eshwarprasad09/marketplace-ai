
import fitz  # PyMuPDF

from pathlib import Path


def extract_pdf_text(file_path: Path) -> str:

    # Open the uploaded PDF document.
    document = fitz.open(file_path)

    # Store extracted text from all pages.
    extracted_pages = []

    try:

        # Iterate through every page in the PDF.
        for page_number, page in enumerate(document):

            # Extract text from the current page.
            page_text = page.get_text("text")

            # Preserve page boundaries in the extracted content.
            if page_text.strip():
                extracted_pages.append(
                    f"Page {page_number + 1}\n{page_text}"
                )

    finally:

        # Always close the PDF document.
        document.close()

    # Combine all extracted page text.
    return "\n\n".join(extracted_pages)

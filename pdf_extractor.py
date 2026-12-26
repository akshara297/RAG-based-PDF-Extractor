from __future__ import annotations

import hashlib
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import chromadb
import pytesseract
from pdf2image import convert_from_bytes
from pypdf import PdfReader

# Keep this path consistent with app.py. Do not use a second ./chroma_db folder.
APP_DIR = Path(__file__).resolve().parent
CHROMA_DIR = APP_DIR / "data" / "chroma"
COLLECTION_NAME = "pdf_chunks"

# These defaults match the paths confirmed on this Windows computer.
# Environment variables can override them on another computer.
TESSERACT_EXE = os.getenv(
    "TESSERACT_EXE",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
)
POPPLER_PATH = os.getenv(
    "POPPLER_PATH",
    r"C:\Users\aksha\Downloads\Release-26.09.0-0\poppler-26.09.0\Library\bin",
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MIN_TEXT_CHARACTERS = 30
OCR_DPI = 200
RELEVANCE_THRESHOLD = 0.50


def create_collection() -> Any:
    """Create or open the persistent cosine-distance collection."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def configure_ocr() -> None:
    """Configure the installed Windows Tesseract and Poppler executables."""
    tesseract_path = Path(TESSERACT_EXE)
    poppler_path = Path(POPPLER_PATH)

    if not tesseract_path.is_file():
        raise RuntimeError(
            "Tesseract executable was not found. Check TESSERACT_EXE in "
            "pdf_extractor.py. Expected: "
            f"{tesseract_path}"
        )

    if not poppler_path.is_dir():
        raise RuntimeError(
            "Poppler bin folder was not found. Check POPPLER_PATH in "
            "pdf_extractor.py. Expected: "
            f"{poppler_path}"
        )

    pytesseract.pytesseract.tesseract_cmd = str(tesseract_path)


def normalize_text(text: str) -> str:
    """Collapse repeated whitespace while preserving readable word spacing."""
    return re.sub(r"\s+", " ", text or "").strip()


def extract_pdf_pages(pdf_bytes: bytes) -> tuple[list[dict[str, Any]], list[int], list[int]]:
    """
    Extract text page by page.
    If a page has too little selectable text, run OCR on that page.
    Returns page records, pages where OCR was attempted, and pages still unreadable.
    """
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")

    reader = PdfReader(BytesIO(pdf_bytes))

    if reader.is_encrypted:
        raise ValueError(
            "This PDF is password-protected. Please upload an unlocked PDF."
        )

    pages: list[dict[str, Any]] = []
    pages_needing_ocr: list[int] = []

    for page_number, page in enumerate(reader.pages, start=1):
        extracted_text = normalize_text(page.extract_text() or "")
        pages.append(
            {
                "page": page_number,
                "text": extracted_text,
                "method": "text" if len(extracted_text) >= MIN_TEXT_CHARACTERS else "",
            }
        )

        if len(extracted_text) < MIN_TEXT_CHARACTERS:
            pages_needing_ocr.append(page_number)

    ocr_pages: list[int] = []
    unreadable_pages: list[int] = []

    if pages_needing_ocr:
        configure_ocr()

        for page_number in pages_needing_ocr:
            try:
                images = convert_from_bytes(
                    pdf_bytes,
                    dpi=OCR_DPI,
                    first_page=page_number,
                    last_page=page_number,
                    poppler_path=POPPLER_PATH,
                    fmt="png",
                )

                if not images:
                    unreadable_pages.append(page_number)
                    continue

                try:
                    ocr_text = normalize_text(
                        pytesseract.image_to_string(images[0], lang="eng")
                    )
                finally:
                    for image in images:
                        image.close()

                ocr_pages.append(page_number)

                # Keep whichever extraction produced more usable text.
                if len(ocr_text) > len(pages[page_number - 1]["text"]):
                    pages[page_number - 1]["text"] = ocr_text
                    pages[page_number - 1]["method"] = "ocr"
                elif pages[page_number - 1]["text"]:
                    pages[page_number - 1]["method"] = "text"

                if not pages[page_number - 1]["text"]:
                    unreadable_pages.append(page_number)

            except Exception as exc:
                raise RuntimeError(
                    f"OCR failed on PDF page {page_number}. "
                    "Check the Tesseract and Poppler paths and try again. "
                    f"Details: {exc}"
                ) from exc

    # Pages with sufficient selectable text never need OCR.
    for page in pages:
        if not page["method"] and page["text"]:
            page["method"] = "text"

    return pages, ocr_pages, unreadable_pages


def split_into_chunks(
    text: str,
    size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping character chunks, preferring word boundaries."""
    text = normalize_text(text)

    if not text:
        return []
    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def make_chunks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create chunks while preserving page number and extraction method."""
    all_chunks: list[dict[str, Any]] = []

    for page in pages:
        page_chunks = split_into_chunks(page["text"])

        for chunk_number, chunk_text in enumerate(page_chunks, start=1):
            all_chunks.append(
                {
                    "text": chunk_text,
                    "page": int(page["page"]),
                    "chunk": chunk_number,
                    "method": page.get("method", "text"),
                }
            )

    return all_chunks


def index_pdf(
    pdf_bytes: bytes,
    filename: str,
    collection: Any,
) -> tuple[str, int, list[int], list[int]]:
    """
    Extract/OCR, chunk and upsert one PDF.
    The SHA-256 ID makes re-indexing identical PDF bytes idempotent.
    """
    document_id = hashlib.sha256(pdf_bytes).hexdigest()
    pages, ocr_pages, unreadable_pages = extract_pdf_pages(pdf_bytes)
    chunks = make_chunks(pages)

    if not chunks:
        raise ValueError(
            "No usable text could be extracted from this PDF, even after OCR. "
            "The PDF may be blank, damaged, or contain text that OCR cannot read."
        )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for item in chunks:
        page_number = item["page"]
        chunk_number = item["chunk"]

        ids.append(f"{document_id}:p{page_number}:c{chunk_number}")
        documents.append(item["text"])
        metadatas.append(
            {
                "document_id": document_id,
                "filename": filename,
                "page": page_number,
                "chunk": chunk_number,
                "extraction_method": item["method"],
            }
        )

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
    )

    return document_id, len(chunks), ocr_pages, unreadable_pages

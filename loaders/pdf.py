"""PDF loading, cleaning, and page-aware chunking."""

from pathlib import Path

import pymupdf
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pypdf_pages(pdf_path: str | Path) -> list[Document]:
    """Extract one searchable Document per PDF page, with citation metadata."""
    pdf_path = str(pdf_path)
    documents = []
    # Open the PDF as bytes and automatically close it after reading.
    with open(pdf_path, "rb") as file:
        reader = PdfReader(file)
        # Normalize metadata keys such as /Author to author.
        pdf_metadata = {
            key.lstrip("/").lower(): str(value)
            for key, value in (reader.metadata or {}).items()
        }
        # Page labels are the numbers or names displayed in a PDF viewer.
        page_labels = reader.page_labels

        # Build one Document per page so each retrieved chunk can cite its source.
        for page_index, page in enumerate(reader.pages):
            documents.append(
                Document(
                    # Use an empty string when the page contains no extractable text.
                    page_content=page.extract_text() or "",
                    metadata={
                        # Combine shared PDF details with this specific page's metadata.
                        **pdf_metadata,
                        "source": pdf_path,
                        "total_pages": len(reader.pages),
                        "page": page_index,
                        "page_label": page_labels[page_index],
                    },
                )
            )
    return documents


def load_pymupdf_pages(pdf_path: str | Path) -> list[Document]:
    """Extract one Document per page using PyMuPDF."""
    pdf_path = str(pdf_path)
    documents = []
    # Keep the PDF open while reading pages, then close it automatically.
    with pymupdf.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf):
            documents.append(
                Document(
                    page_content=page.get_text(),
                    metadata={
                        **(pdf.metadata or {}),
                        "source": pdf_path,
                        "file_path": pdf_path,
                        "total_pages": len(pdf),
                        "page": page_index,
                        # Use the displayed page label, falling back to one-based numbering.
                        "page_label": page.get_label() or str(page_index + 1),
                    },
                )
            )
    return documents


def clean_text(text: str) -> str:
    """Normalize whitespace and common PDF ligatures in prose."""
    # Remove line breaks and excess spaces introduced by PDF layout.
    text = " ".join(text.split())
    # Ligatures are single characters representing combinations of letters.
    return text.replace("ﬁ", "fi").replace("ﬂ", "fl")


class SmartPDFProcessor:
    """Load a PDF, normalize prose, and split it with page metadata."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100):
        # Use one splitter with consistent settings for every page.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def process_pdf(self, pdf_path: str) -> list[Document]:
        pages = load_pypdf_pages(pdf_path)
        processed_chunks = []

        # Split pages independently to keep source-page citations accurate.
        for page_num, page in enumerate(pages, start=1):
            cleaned_text = clean_text(page.page_content)
            # Skip blank pages while keeping short but meaningful page content.
            if not cleaned_text:
                continue

            # Preserve the loader's zero-based page index for retrieval citations.
            metadata = {
                **page.metadata,
                "page_number": page_num,
                "total_pages": len(pages),
                "chunk_method": "smart_pdf_processor",
                "page_char_count": len(cleaned_text),
            }
            # Every chunk receives a copy of its source page's metadata.
            chunks = self.text_splitter.create_documents(
                texts=[cleaned_text], metadatas=[metadata]
            )
            processed_chunks.extend(chunks)

        return processed_chunks

"""Plain-text and structural Word document loading."""

from pathlib import Path

import docx2txt
from langchain_core.documents import Document
from unstructured.partition.docx import partition_docx

from ._elements import elements_to_documents


def load_word_file(file_path: str | Path) -> list[Document]:
    """Extract all text from a Word file into one Document."""
    # docx2txt flattens the document's contents into a single text string.
    return [
        Document(
            page_content=docx2txt.process(str(file_path)),
            metadata={"source": str(file_path)},
        )
    ]


def load_word_elements(file_path: str | Path) -> list[Document]:
    """Extract titles, paragraphs, lists, and other structural elements."""
    # Partitioning preserves detected content boundaries and element categories.
    elements = partition_docx(filename=str(file_path))
    return elements_to_documents(elements, file_path)

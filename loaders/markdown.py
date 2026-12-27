"""Markdown file and directory loading."""

from pathlib import Path

from langchain_core.documents import Document
from unstructured.partition.md import partition_md

from ._elements import elements_to_documents


def load_markdown_file(file_path: str | Path) -> list[Document]:
    """Combine the extracted elements of a Markdown file into one Document."""
    elements = partition_md(filename=str(file_path))
    # Separate elements with blank lines to preserve readable paragraph boundaries.
    return [
        Document(
            page_content="\n\n".join(element.text for element in elements),
            metadata={"source": str(file_path)},
        )
    ]


def load_markdown_directory(
    directory: str | Path, pattern: str = "*.md"
) -> list[Document]:
    """Recursively load each detected structural element as a Document."""
    documents = []
    # Visit Markdown files in nested folders as well as the top-level directory.
    for file_path in sorted(Path(directory).rglob(pattern)):
        if file_path.is_file():
            elements = partition_md(filename=str(file_path))
            # Keep element Documents individually for more focused retrieval.
            documents.extend(elements_to_documents(elements, file_path))
    return documents

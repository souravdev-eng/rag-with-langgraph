"""Shared conversion of Unstructured elements to LangChain Documents."""

from collections.abc import Iterable
from pathlib import Path

from langchain_core.documents import Document
from unstructured.documents.elements import Element


def elements_to_documents(
    elements: Iterable[Element], file_path: str | Path
) -> list[Document]:
    """Keep the text and structural metadata of each extracted element."""
    # Convert the parser's elements into the Document format used by retrievers.
    return [
        Document(
            page_content=element.text,
            metadata={
                **element.metadata.to_dict(),
                # Explicit source and category make it possible to trace and filter results.
                "source": str(file_path),
                "category": element.category,
                "element_id": element.id,
            },
        )
        for element in elements
    ]

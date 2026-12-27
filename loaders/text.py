"""Plain-text file and directory loaders."""

from pathlib import Path

from langchain_core.documents import Document


def load_text_file(file_path: str | Path, encoding: str = "utf-8") -> list[Document]:
    """Read one text file and preserve its source path."""
    path = Path(file_path)
    # Return a list even for one file so it can go directly into split_documents().
    return [
        Document(
            page_content=path.read_text(encoding=encoding),
            metadata={"source": str(path)},
        )
    ]


def load_text_directory(
    directory: str | Path, pattern: str = "*.txt", encoding: str = "utf-8"
) -> list[Document]:
    """Recursively load matching text files in a consistent order."""
    documents = []
    # Sort the matches so the same source files always appear in the same order.
    for file_path in sorted(Path(directory).rglob(pattern)):
        if file_path.is_file():
            documents.extend(load_text_file(file_path, encoding=encoding))
    return documents

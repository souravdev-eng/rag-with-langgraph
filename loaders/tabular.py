"""CSV row loading and Excel sheet or table loading."""

import csv
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from langchain_core.documents import Document
from unstructured.partition.xlsx import partition_xlsx

from ._elements import elements_to_documents


def load_csv_rows(file_path: str | Path, encoding: str = "utf-8") -> Iterator[dict]:
    """Yield one dictionary per CSV row with the headers as keys."""
    with open(file_path, encoding=encoding, newline="") as file:
        yield from csv.DictReader(file)


def load_csv_documents(file_path: str | Path, encoding: str = "utf-8") -> list[Document]:
    """Create one Document per CSV row, preserving column names."""
    documents = []
    for row_index, row in enumerate(load_csv_rows(file_path, encoding)):
        content = "\n".join(f"{key}: {value}" for key, value in row.items())
        documents.append(
            Document(
                page_content=content,
                metadata={"source": str(file_path), "row": row_index},
            )
        )
    return documents


def process_csv_intelligently(filepath: str | Path) -> list[Document]:
    """Represent each product as readable text with filterable metadata."""
    filepath = str(filepath)
    df = pd.read_csv(filepath)
    documents = []
    for idx, row in df.iterrows():
        # Format each product as a readable passage for semantic retrieval.
        content = (
            f"Product Information:\n"
            f"Name: {row['Product']}\n"
            f"Category: {row['Category']}\n"
            f"Price: ${row['Price']:.2f}\n"
            f"Stock: {row['Stock']} units\n"
            f"Description: {row['Description']}"
        )
        doc = Document(
            page_content=content,
            # Retain numeric and category fields for downstream metadata filters.
            metadata={
                "source": filepath,
                "row_index": idx,
                "product_name": row["Product"],
                "category": row["Category"],
                "price": float(row["Price"]),
                "data_type": "product_info",
            },
        )
        documents.append(doc)
    return documents


def process_excel_with_pandas(filepath: str | Path) -> list[Document]:
    """Create one document per sheet, including its schema and row count."""
    filepath = str(filepath)
    documents = []
    with pd.ExcelFile(filepath) as workbook:
        for sheet_name in workbook.sheet_names:
            df = workbook.parse(sheet_name)
            # Include the sheet schema and its rows so the table has context.
            sheet_content = (
                f"Sheet: {sheet_name}\n"
                f"Columns: {', '.join(map(str, df.columns))}\n"
                f"Rows: {len(df)}\n\n"
                f"{df.to_string(index=False)}"
            )
            doc = Document(
                page_content=sheet_content,
                metadata={
                    "source": filepath,
                    "sheet_name": sheet_name,
                    "num_rows": len(df),
                    "num_columns": len(df.columns),
                    "data_type": "excel_sheet",
                },
            )
            documents.append(doc)
    return documents


def load_excel_elements(file_path: str | Path) -> list[Document]:
    """Extract table elements and their structural metadata."""
    # The parser can retain an HTML representation of tables in element metadata.
    elements = partition_xlsx(filename=str(file_path))
    return elements_to_documents(elements, file_path)

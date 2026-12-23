"""SQLite schema inspection and retrieval document creation."""

import sqlite3
from contextlib import closing
from pathlib import Path

from langchain_core.documents import Document


def inspect_sqlite(db_path: str | Path, sample_limit: int = 3) -> list[dict]:
    """Return table names, schema definitions, and a few example rows."""
    table_info = []
    with closing(sqlite3.connect(db_path)) as conn:
        # Query SQLite's catalog for user-created tables and their schema definitions.
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()

        for table_name, schema in tables:
            # Quote identifiers discovered in the database catalog.
            quoted_table = '"' + table_name.replace('"', '""') + '"'
            # Bind the row limit as a query parameter to keep the sample small.
            sample_rows = conn.execute(
                f"SELECT * FROM {quoted_table} LIMIT ?", (sample_limit,)
            ).fetchall()
            table_info.append(
                {"name": table_name, "schema": schema, "sample_rows": sample_rows}
            )
    return table_info


def sql_to_documents(db_path: str | Path) -> list[Document]:
    """Create table summaries and employee-project relationship documents."""
    db_path = str(db_path)
    documents = []
    with closing(sqlite3.connect(db_path)) as conn:
        tables = conn.execute("""
            SELECT name FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name
        """).fetchall()

        for (table_name,) in tables:
            # SQLite identifiers cannot use value parameters; quote discovered names.
            quoted_table = '"' + table_name.replace('"', '""') + '"'
            # Get column names and the exact row count for the table summary.
            columns = conn.execute(f"PRAGMA table_info({quoted_table})").fetchall()
            column_names = [column[1] for column in columns]
            num_records = conn.execute(
                f"SELECT COUNT(*) FROM {quoted_table}"
            ).fetchone()[0]
            rows = conn.execute(f"SELECT * FROM {quoted_table} LIMIT 5").fetchall()
            # Pair columns with values so sample records are self-describing.
            records = "\n".join(str(dict(zip(column_names, row))) for row in rows)
            table_content = (
                f"Table: {table_name}\n"
                f"Columns: {', '.join(column_names)}\n"
                f"Total records: {num_records}\n\n"
                f"Sample records:\n{records}"
            )
            documents.append(
                Document(
                    page_content=table_content,
                    metadata={
                        "source": db_path,
                        "table_name": table_name,
                        "num_records": num_records,
                        "data_type": "sql_table",
                    },
                )
            )

        # Join the sample tables to make relationships explicit in the text.
        relationships = conn.execute("""
            SELECT e.name, e.role, p.name, p.status
            FROM employees e
            JOIN projects p ON e.id = p.lead_id
            ORDER BY p.id
        """).fetchall()
        relationship_text = "\n".join(
            f"{name} ({role}) leads {project} — Status: {status}"
            for name, role, project, status in relationships
        )
        documents.append(
            Document(
                page_content=f"Employee-Project Relationships:\n\n{relationship_text}",
                metadata={
                    "source": db_path,
                    "data_type": "sql_relationships",
                    "query": "employee_project_join",
                },
            )
        )
    return documents

"""JSON object and JSON Lines document loading."""

import json
from pathlib import Path

import jq
from langchain_core.documents import Document


def load_json_documents(file_path: str | Path, jq_schema: str) -> list[Document]:
    """Create one Document per item selected by a jq expression."""
    with open(file_path, encoding="utf-8") as file:
        data = json.load(file)

    # Run the query against the parsed JSON, then serialize each selected item.
    records = jq.compile(jq_schema).input_value(data).all()
    return [
        Document(
            # Keep plain strings as text; serialize structured values as JSON.
            page_content=record if isinstance(record, str) else json.dumps(record),
            metadata={"source": str(file_path), "seq_num": index},
        )
        for index, record in enumerate(records, start=1)
    ]


def load_jsonl_documents(file_path: str | Path) -> list[Document]:
    """Read one JSON object per nonempty line."""
    documents = []
    with open(file_path, encoding="utf-8") as file:
        # JSONL is line-based, so the whole file need not be parsed at once.
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            documents.append(
                Document(
                    page_content=json.dumps(record),
                    metadata={"source": str(file_path), "seq_num": len(documents) + 1},
                )
            )
    return documents


def process_json_intelligently(filepath: str | Path) -> list[Document]:
    """Convert nested employee objects into readable profiles."""
    filepath = str(filepath)
    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    for employee in data.get("employees", []):
        # Keep each employee's projects together with their profile.
        project_lines = [
            f"- {project['name']} (Status: {project['status']})"
            for project in employee.get("projects", [])
        ]
        content = (
            f"Employee Profile:\n"
            f"Name: {employee['name']}\n"
            f"Role: {employee['role']}\n"
            f"Skills: {', '.join(employee['skills'])}\n\n"
            "Projects:\n" + "\n".join(project_lines)
        )
        documents.append(
            Document(
                page_content=content,
                # Expose employee information as filterable metadata.
                metadata={
                    "source": filepath,
                    "data_type": "employee_profile",
                    "employee_id": employee["id"],
                    "employee_name": employee["name"],
                    "role": employee["role"],
                },
            )
        )
    return documents

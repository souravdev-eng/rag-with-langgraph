"""Recreate the sample files used by the ingestion notebooks."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from textwrap import dedent

import pandas as pd


def create_sample_text_files() -> None:
    """Create the two demonstration text files."""
    Path("data/text_files").mkdir(parents=True, exist_ok=True)

    # dedent removes Python code indentation from the text saved to disk.
    sample_texts = {
        "data/text_files/python_intro.txt": dedent("""\
            Python Programming Introduction

            Python is a high-level, interpreted programming language known for its simplicity and readability.
            Created by Guido van Rossum and first released in 1991, Python has become one of the most popular
            programming languages in the world.

            Key Features:
            - Easy to learn and use
            - Extensive standard library
            - Cross-platform compatibility
            - Strong community support

            Python is widely used in web development, data science, artificial intelligence, and automation."""),
        "data/text_files/machine_learning.txt": dedent("""\
            Machine Learning Basics

            Machine learning is a subset of artificial intelligence that enables systems to learn and improve
            from experience without being explicitly programmed. It focuses on developing computer programs
            that can access data and use it to learn for themselves.

            Types of Machine Learning:
            1. Supervised Learning: Learning with labeled data
            2. Unsupervised Learning: Finding patterns in unlabeled data
            3. Reinforcement Learning: Learning through rewards and penalties

            Applications include image recognition, speech processing, and recommendation systems."""),
    }

    # Re-create the same fixtures on every run for repeatable splitter examples.
    for filepath, content in sample_texts.items():
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

    print("✅ Sample text files created!")


def create_sample_spreadsheets() -> None:
    """Create the product CSV and inventory workbook."""
    Path("data/structured_files").mkdir(parents=True, exist_ok=True)

    # Create sample data
    data = {
        "Product": ["Laptop", "Mouse", "Keyboard", "Monitor", "Webcam"],
        "Category": [
            "Electronics",
            "Accessories",
            "Accessories",
            "Electronics",
            "Electronics",
        ],
        "Price": [999.99, 29.99, 79.99, 299.99, 89.99],
        "Stock": [50, 200, 150, 75, 100],
        "Description": [
            "High-performance laptop with 16GB RAM and 512GB SSD",
            "Wireless optical mouse with ergonomic design",
            "Mechanical keyboard with RGB backlighting",
            "27-inch 4K monitor with HDR support",
            "1080p webcam with noise cancellation",
        ],
    }

    # Save as CSV
    df = pd.DataFrame(data)
    df.to_csv("data/structured_files/products.csv", index=False)

    # Generate the summary from the product data to keep both sheets consistent.
    summary = df.groupby("Category", as_index=False).agg(
        Total_Items=("Product", "count"),
        Total_Value=("Price", "sum"),
    )
    summary["Total_Value"] = summary["Total_Value"].round(2)

    # Write both DataFrames to distinct sheets in the same workbook.
    with pd.ExcelWriter("data/structured_files/inventory.xlsx") as writer:
        df.to_excel(writer, sheet_name="Products", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)


def create_sample_json_files() -> None:
    """Create sample JSON and JSON Lines files."""
    Path("data/json_files").mkdir(parents=True, exist_ok=True)

    # Sample nested JSON data
    json_data = {
        "company": "TechCorp",
        "employees": [
            {
                "id": 1,
                "name": "John Doe",
                "role": "Software Engineer",
                "skills": ["Python", "JavaScript", "React"],
                "projects": [
                    {"name": "RAG System", "status": "In Progress"},
                    {"name": "Data Pipeline", "status": "Completed"},
                ],
            },
            {
                "id": 2,
                "name": "Jane Smith",
                "role": "Data Scientist",
                "skills": ["Python", "Machine Learning", "SQL"],
                "projects": [
                    {"name": "ML Model", "status": "In Progress"},
                    {"name": "Analytics Dashboard", "status": "Planning"},
                ],
            },
        ],
        "departments": {
            "engineering": {"head": "Mike Johnson", "budget": 1000000, "team_size": 25},
            "data_science": {"head": "Sarah Williams", "budget": 750000, "team_size": 15},
        },
    }

    with open("data/json_files/company_data.json", "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)

    # Save JSON Lines format
    jsonl_data = [
        {"timestamp": "2024-01-01", "event": "user_login", "user_id": 123},
        {"timestamp": "2024-01-01", "event": "page_view", "user_id": 123, "page": "/home"},
        {"timestamp": "2024-01-01", "event": "purchase", "user_id": 123, "amount": 99.99},
    ]

    # Each event occupies one line, making the file suitable for line-by-line loading.
    with open("data/json_files/events.jsonl", "w", encoding="utf-8") as f:
        for item in jsonl_data:
            f.write(json.dumps(item) + "\n")


def create_sample_database() -> None:
    """Create and populate the demonstration SQLite database."""
    Path("data/databases").mkdir(parents=True, exist_ok=True)
    db_path = "data/databases/company.db"

    # Use a transaction and explicitly close the SQLite connection after setup.
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                id INTEGER PRIMARY KEY, name TEXT, role TEXT,
                department TEXT, salary REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY, name TEXT, status TEXT,
                budget REAL, lead_id INTEGER
            )
        """)

    # Insert sample data
    employees = [
        (1, "John Doe", "Senior Developer", "Engineering", 95000),
        (2, "Jane Smith", "Data Scientist", "Analytics", 105000),
        (3, "Mike Johnson", "Product Manager", "Product", 110000),
        (4, "Sarah Williams", "DevOps Engineer", "Engineering", 98000),
    ]

    projects = [
        (1, "RAG Implementation", "Active", 150000, 1),
        (2, "Data Pipeline", "Completed", 80000, 2),
        (3, "Customer Portal", "Planning", 200000, 3),
        (4, "ML Platform", "Active", 250000, 2),
    ]

    # Fixed IDs make rerunning this sample safe: existing rows are replaced.
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executemany(
            "INSERT OR REPLACE INTO employees VALUES (?, ?, ?, ?, ?)", employees
        )
        conn.executemany("INSERT OR REPLACE INTO projects VALUES (?, ?, ?, ?, ?)", projects)
        for row in conn.execute("SELECT id, name, role FROM employees ORDER BY id"):
            print(row)

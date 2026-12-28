"""Managed RAG with Pinecone. Run with uv run --extra pinecone."""

import os
import time
from hashlib import sha256

from common import TOP_K, build_rag_chain, embed_chunks, load_chunks, run_questions
from pinecone import NotFoundError, Pinecone
from pinecone.models.documents.score_by import DenseVectorQuery

INDEX_NAME = "rag-library-minilm"


def main():
    if not os.getenv("PINECONE_API_KEY"):
        raise SystemExit("Set PINECONE_API_KEY in the repository's .env file.")

    chunks = load_chunks()
    model, vectors = embed_chunks(chunks)

    pc = Pinecone()
    if not pc.indexes.exists(name=INDEX_NAME):
        pc.indexes.create(
            name=INDEX_NAME,
            schema={"fields": {"embedding": {
                "type": "dense_vector",
                "dimension": vectors.shape[1],
                "metric": "cosine",
            }}},
            deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
        )
    index = pc.index(name=INDEX_NAME)

    # A changed guide gets a fresh namespace so old passages cannot match.
    namespace = sha256("\n\n".join(chunks).encode()).hexdigest()[:16]
    documents = [
        {"_id": str(row), "embedding": vectors[row].tolist(), "text": chunk}
        for row, chunk in enumerate(chunks)
    ]
    index.documents.upsert(namespace=namespace, documents=documents)

    # Writes may take a moment to become searchable.
    for _ in range(30):
        time.sleep(1)
        try:
            stats = index.namespaces.describe(name=namespace)
        except NotFoundError:
            continue
        if stats.record_count >= len(chunks):
            break
    else:
        raise TimeoutError("Pinecone is still indexing the guide. Run again shortly.")

    def retrieve(question):
        query = model.encode(question, normalize_embeddings=True)
        results = index.documents.search(
            namespace=namespace,
            score_by=[DenseVectorQuery(field="embedding", values=query.tolist())],
            top_k=TOP_K,
            include_fields=["text"],
        )
        return [match.text for match in results.matches]

    chain = build_rag_chain(retrieve)
    run_questions(chain)


if __name__ == "__main__":
    main()

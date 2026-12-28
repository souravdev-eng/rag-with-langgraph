"""Local RAG with a FAISS index on disk."""

from pathlib import Path

import faiss
from common import TOP_K, build_rag_chain, embed_chunks, load_chunks, run_questions


def main():
    chunks = load_chunks()
    model, vectors = embed_chunks(chunks)

    # With unit-length vectors, inner product equals cosine similarity.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    path = Path(__file__).with_name("library.faiss")
    faiss.write_index(index, str(path))

    # FAISS returns row numbers. The original list holds the passage text.
    index = faiss.read_index(str(path))
    def retrieve(question):
        query = model.encode([question], normalize_embeddings=True)
        _, rows = index.search(query, TOP_K)
        return [chunks[row] for row in rows[0] if row != -1]

    chain = build_rag_chain(retrieve)
    run_questions(chain)


if __name__ == "__main__":
    main()

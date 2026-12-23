# Section 4 – Hybrid Search Strategies

Learn how retrieval systems combine keyword matching, semantic relevance, and diversity to select better evidence for a RAG application.

Start with the [embeddings lesson](../02-vector-embeddings-and-vector-databases/embedding.ipynb) and [advanced chunking](../03-advanced-chunking-and-preprocessing/semanti_chunking.ipynb) for a refresher on vectors, cosine similarity, and document boundaries.

## Learning path

| Notebook | What you will learn |
|---|---|
| [1. Dense and sparse retrieval](1-densesparse.ipynb) | BM25 keyword ranking, dense vectors, reciprocal rank fusion (RRF), and retrieval weights |
| [2. Reranking](2-reranking.ipynb) | Candidate retrieval, cross-encoders, FlashRank, ranking comparisons, and optional LLM reranking |
| [3. Maximal Marginal Relevance](3-mmr.ipynb) | Relevance, redundancy, diversity, candidate pools, and the lambda parameter |

The main examples run locally with Hugging Face embeddings, FAISS, BM25, and FlashRank. Models download on their first run. The optional hosted LLM cells require an OpenAI API key and are disabled by default.

## How the techniques connect

```mermaid
flowchart TD
    Q[User question] --> A[Dense retrieval]
    Q --> B[Sparse retrieval]
    A --> C[Rank fusion]
    B --> C
    C --> D[Candidate documents]
    D --> E[Optional reranking]
    E --> F[Selected context]
    F --> G[Language model]
    Q --> G
    G --> H[Answer]
```

MMR is another way to select a subset from candidate vectors when the retrieved passages contain repeated information. You can evaluate it independently alongside hybrid retrieval and reranking. The combination and order of stages depend on your retrieval needs.

## 1. Dense and sparse retrieval

Dense retrieval uses embeddings to find related meaning. BM25 uses token matches, term frequency, inverse document frequency, and document-length adjustment.

Hybrid retrieval combines ranked results. LangChain's EnsembleRetriever uses weighted reciprocal rank fusion. Each document receives a contribution of `weight / (rank + c)` from every retriever that returned it. The constant c controls how strongly rank positions influence the contribution.

| Experiment | Dense weight | Sparse weight |
|---|---:|---:|
| Favor keyword matches | 0.1 | 0.9 |
| Equal influence | 0.5 | 0.5 |
| Favor semantic matches | 0.9 | 0.1 |

Test these settings with the actual model and the exact identifier ZX-491 in the notebook. Review the returned text and learn how the weights influence its position.

## 2. Reranking

A fast retriever collects a candidate list. A reranker compares the query against each candidate again, then orders the candidates by its relevance scores. FlashRank uses a cross-encoder model, which processes query and document text together. The notebook compares its ranks with the original dense results.

An LLM can also propose ranking decisions. The optional example requests structured document IDs, validates them, and retains every candidate once.

A reranker is limited to the documents retrieved at the first stage. Adjust the candidate count to make relevant evidence available before narrowing the list.

## 3. Maximal Marginal Relevance (MMR)

MMR favors passages related to the query while penalizing similarity to passages already selected.

`MMR score = lambda × relevance − (1 − lambda) × redundancy`

Relevance is cosine similarity to the query. Redundancy is the maximum cosine similarity to a passage already selected. The first selected passage is the most relevant candidate in the implementation demonstrated here.

| Parameter | Meaning |
|---|---|
| `k` | Number of final passages |
| `fetch_k` | Candidate pool size |
| `lambda_mult` | Balance between relevance and diversity, ranging from 0 to 1 |

Higher lambda favors relevance after the first selection, while lower lambda favors diversity. The notebook compares actual passages and similarity measurements across several settings.

## Practice and evaluation

- Compare keyword and paraphrased queries against both dense and sparse search.
- Change fusion weights and inspect the ranking of an exact error code.
- Compare the same candidate set before and after reranking.
- Change the candidate count and the final context count.
- Inspect whether MMR covers multiple aspects of a question without including unrelated passages.

For real applications, use a representative set of questions with known supporting documents. Measure evidence coverage, ranking quality, context length, and retrieval latency alongside visual inspection. Similarity, BM25, RRF, cross-encoder, and MMR scores have different meanings and scales.

## Sample data

- [LangChain sample text](langchain_sample.txt) for the reranking lesson.
- [LangChain RAG dataset](langchain_rag_dataset.txt) for the MMR lesson.

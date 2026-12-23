# Section 3 – Advanced Chunking and Preprocessing

Learn how document boundaries affect the context retrieved by a RAG application.

Open [the semantic chunking notebook](semanti_chunking.ipynb) and run its cells in order. It uses a small [sample document](langchain_intro.txt) containing two topics. The main examples use a local embedding model and FAISS, so they require no API key. The model downloads on its first run. The optional generation example requires an OpenAI API key.

## Learning path

1. Clean prose while preserving punctuation, paragraphs and source metadata.
2. Compare fixed-size chunks, overlap and recursive splitting.
3. Use cosine similarity to measure changes between neighboring sentences.
4. Explore different thresholds using the visual comparison and expandable threshold explorer.
5. Build a reusable semantic chunker.
6. Compare custom chunking with LangChain's SemanticChunker.
7. Test the retrieved evidence using the same questions and embedding model.

For an introduction to embeddings, geometry and similarity, review [section 2](../02-vector-embeddings-and-vector-databases/embedding.ipynb).

## How semantic chunking works

```mermaid
flowchart TD
    A[Source document] --> B[Clean prose]
    B --> C[Split into sentences]
    C --> D[Embed sentences]
    D --> E[Compare adjacent embeddings]
    E --> F{Similarity below threshold?}
    F -- Yes --> G[Start new chunk]
    F -- No --> H[Continue current chunk]
    G --> I[Store chunks and source metadata]
    H --> I
    I --> J[Retrieve relevant context]
```

A threshold controls where a chunk ends. For example, with a custom similarity threshold of 0.60, a pair scoring 0.82 stays together. A pair scoring 0.20 starts a new chunk.

LangChain's `SemanticChunker` identifies topic boundaries using embeddings. Its `buffer_size` controls how many sentences on each side contribute to the comparison. With a buffer of 0, it compares individual sentences. With a buffer of 1, it also considers one neighbor on either side if available.

The notebook uses `breakpoint_threshold_type="percentile"` and `breakpoint_threshold_amount=75`, so distances above the 75th percentile mark new chunks. The custom implementation uses an absolute similarity score, while the percentile cutoff is calculated from the document's cosine distances.

## Compare the strategies

| Strategy | How it chooses boundaries | Trade-off |
|---|---|---|
| Fixed size | A character limit with optional overlap | Predictable lengths, possible cuts inside words |
| Recursive | Paragraph, line and word separators | Usually readable, may combine unrelated topics |
| Custom semantic | Adjacent sentence similarity below a chosen cutoff | Intuitive threshold, variable chunk lengths |
| LangChain semantic | Large distance changes based on the selected rule | Configurable buffering and cutoffs, additional embedding work |

The notebook compares chunk sizes and the retrieved text for every strategy. In the sample run, both semantic strategies retrieved the sentence about agents for the LangChain question at rank one. All four retrieved Paris for the Eiffel Tower question. Results depend on the model, source and settings.

## Practice questions

- What is the effect of increasing overlap?
- What happens to chunk boundaries when you raise the custom similarity threshold?
- Why does the LangChain percentile work differently from the custom threshold?
- How might a very large chunk affect retrieval and the amount of context sent to the LLM?
- How would you compare chunking strategies using a larger set of reference questions?

Use the sample as a starting point, then measure evidence coverage, retrieval latency and context size on your own documents.

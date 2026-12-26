# Section 05 – Query Enhancement

This section follows the original bootcamp sequence, with additional learning notes, developer comments and retrieval comparisons.

| Notebook | Learning goal | Visual notes |
|---|---|---|
| [1. Query expansion](1-query_expansion.ipynb) | Reformulate a query with relevant synonyms and compare results with the original question. | [Query drift](images/query-expansion.webp) |
| [2. Query decomposition](2-query_decomposition.ipynb) | Split a complex question into self-contained sub-questions and retrieve evidence for each one. | [Three searches](images/query-decomposition.webp) |
| [3. HyDE](3-HyDE.ipynb) | Generate a hypothetical passage and use its embedding to retrieve real source passages, then use LangChain's HyDE wrapper and a custom prompt. | [Finding the date](images/hyde.webp) |

## How to study

Run each notebook from top to bottom. The original course examples and datasets are retained. The repeated version labels in the LangChain/CrewAI dataset are stripped and duplicate passages removed during indexing, so the retriever can surface more distinct information.

The notebooks use local Hugging Face embeddings with fixed example query transformations by default. To generate fresh transformations and answers with the original hosted-model workflow, set `RUN_LLM = True` and configure the corresponding API key in `.env`. The HyDE Wikipedia example also offers a `USE_LIVE_WIKIPEDIA` flag to fetch the original live source.

## Compare the approaches

| Technique | Retrieval query | When to try it |
|---|---|---|---|
| Expansion | One reformulated question | The original query is short or expressed differently from the indexed passages. |
| Decomposition | Multiple focused sub-questions | The question asks about several entities or aspects. |
| HyDE | Embedding of a hypothetical passage | The question and the likely source text have different writing styles. |

The transformed query is a search aid. Use the retrieved source evidence when generating an answer. Inspect the results to identify query drift, missing facts or repeated context before deciding whether a transformation improved retrieval.

Review [embeddings](../02-vector-embeddings-and-vector-databases/embedding.ipynb) and [hybrid search](../04-hybrid-search-strategies/) if you need a refresher on vectors, ranking and MMR.

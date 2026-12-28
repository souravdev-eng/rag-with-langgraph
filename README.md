# RAG with LangGraph

A hands-on learning repository for **Retrieval-Augmented Generation (RAG)**, from loading your first document to building agentic retrieval workflows with LangGraph.

Learn through Jupyter notebooks, runnable Python examples, visual explanations, and small experiments. Start with the fundamentals and gradually build up to more advanced RAG architectures.

## What is RAG?

Retrieval-Augmented Generation helps a language model answer questions using relevant information from external sources. A typical RAG system prepares documents for retrieval, searches for relevant passages, and passes those passages to the model as context.

```mermaid
flowchart LR
    subgraph Indexing
        A[Documents] --> B[Parse and chunk]
        B --> C[Generate embeddings]
        C --> D[(Vector store)]
    end
    subgraph Retrieval and generation
        E[User question] --> F[Retriever]
        D --> F
        F --> G[Relevant chunks]
        G --> H[Language model]
        E --> H
        H --> I[Answer]
    end
```

LangGraph extends this workflow with state, conditional routing, repeated retrieval, and coordination between agents.

## Learning roadmap

Follow the sections in order if you are new to RAG. The sections are numbered in learning order.

### Foundations

| Section | Topics |
|---|---|
| [01 · Data ingestion and parsing](01-data-ingestion-and-parsing/) | Documents, metadata, text, PDF, Word, CSV, Excel, JSON, SQL, and Markdown |
| [02 · Embeddings and vector databases](02-vector-embeddings-and-vector-databases/) | Vectors, distance, cosine similarity, dot products, normalization, Hugging Face, OpenAI, FAISS, and Chroma |
| [03 · Advanced chunking and preprocessing](03-advanced-chunking-and-preprocessing/) | Fixed-size, recursive, and semantic chunking, overlap, similarity thresholds, and retrieval comparisons |
| [03.1 · End-to-end RAG](03.1-build-full-rag-flow/) | [Walk through FAISS and Pinecone in a notebook](03.1-build-full-rag-flow/full_rag.ipynb) and compare the retrieved passages and answers |

### Advanced retrieval

| Section | Topics |
|---|---|
| [04 · Hybrid search strategies](04-hybrid-search-strategies/) | Dense and sparse search, reranking, and maximal marginal relevance (MMR) |
| [05 · Query enhancement](05-query-enhancement/) | Query expansion, query decomposition, and hypothetical document embeddings (HyDE) |
| [06 · Multimodal RAG](06-multimodal-rag/) | Retrieval and generation over PDF text and images |

### Agentic RAG with LangGraph

| Section | Topics |
|---|---|
| [07 · Agent architecture](07-agent-architecture/) | ReAct, graph nodes, state, reducers, tools, and streaming |
| [08 · Agentic RAG](08-agentic-rag/) | Retriever tools, retrieval decisions, and ReAct workflows |
| [09 · Autonomous RAG](09-autonomous-rag/) | Reasoning, self-reflection, query planning, iterative retrieval, and answer synthesis |
| [10 · Multi-agent RAG](10-multi-agent-rag/) | Coordinating agents and specialized retrieval tools |
| [11 · Corrective RAG (CRAG)](11-corrective-rag/) | Retrieval evaluation and corrective search |
| [12 · Adaptive RAG](12-adaptive-rag/) | Routing queries to an appropriate retrieval strategy |
| [13 · RAG with persistent memory](13-rag-with-persistent-memory/) | Maintaining conversation state across interactions |
| [14 · Cache-Augmented Generation (CAG)](14-cache-augmented-generation/) | Reusing cached context for generation |

## Getting started

### 1. Set up the environment

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) with the repository's dependency lockfile.

```bash
git clone https://github.com/souravdev-eng/rag-with-langgraph.git
cd rag-with-langgraph
uv sync
```

This creates `.venv` and installs the shared [loaders](loaders/) package in editable mode. Select that environment in any notebook to use imports such as `from loaders.tabular import load_csv_documents`. Restart any running kernels after the first install.

### 2. Configure API keys if needed

The first data ingestion examples and local embedding and chunking lessons can run without paid model API calls. The Hugging Face embedding model downloads on its first run.

Create a `.env` file in the repository root for notebooks that use hosted models or search services.

```dotenv
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
```

Set only the keys needed for the notebook you are studying. If an example expects environment variables, load them in the notebook before creating the client.

```python
from dotenv import load_dotenv

load_dotenv()
```

Keep real API keys in your local `.env` file, which is excluded from Git.

### 3. Open a notebook

Open the repository in VS Code with its Python and Jupyter extensions, then select the project's `.venv` Python environment as your notebook kernel.

You can also launch JupyterLab from the terminal.

```bash
uv run --with jupyterlab jupyter lab
```

If you are starting from scratch, begin with these three notebooks.

1. [Data ingestion and text splitting](01-data-ingestion-and-parsing/1-dataingestion.ipynb)
2. [Embeddings and vector search](02-vector-embeddings-and-vector-databases/embedding.ipynb)
3. [Advanced chunking and preprocessing](03-advanced-chunking-and-preprocessing/semanti_chunking.ipynb)

Run cells from top to bottom. Some notebooks use relative paths for local sample files, so run them with their section folder as the working directory.

## How to study

Each foundational lesson is designed to explain the concept, show how it works, and let you experiment with real code.

- **Understand the idea** through plain-language explanations and small examples.
- **Follow the math** with hand calculations, diagrams and visual comparisons.
- **Run the code** using the same example data throughout the lesson.
- **Experiment** by changing settings, queries or models and observing the results.
- **Evaluate retrieval** by inspecting whether the retrieved passages contain the evidence needed to answer a question.

## Tools and libraries

| Area | Libraries |
|---|---|
| LLM applications and orchestration | LangChain, LangGraph |
| Embeddings | Sentence Transformers, Hugging Face, OpenAI |
| Vector search | FAISS, Chroma |
| Document processing | PyPDF, PyMuPDF, Unstructured, pandas |
| Sparse search and reranking | BM25, FlashRank |
| Visualization and notebooks | NumPy, Matplotlib, Jupyter |

## Project status

The foundational sections on data ingestion, embeddings, and advanced chunking have been refreshed for a beginner-friendly workflow. The later sections contain the existing advanced examples and are still being reviewed for compatibility with the updated dependencies.

Optional hosted-model examples require the corresponding API credentials. The local embedding, chunking, and retrieval examples have been validated with real model outputs.

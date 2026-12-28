# 03.1 · End-to-end RAG with FAISS and Pinecone

**[Open the step-by-step notebook](full_rag.ipynb)** to follow each stage and inspect the retrieved passages before generation. Run `uv sync --extra pinecone` from the repository root and select the project's `.venv` kernel.

Both scripts answer three questions about the same fictional [library guide](library.txt).
Compare the two passages printed before each answer. Can you find the evidence for every claim?

## Run from the repository root

Set `OPENAI_API_KEY` in the root `.env` for both examples. Add `PINECONE_API_KEY` for Pinecone.
MiniLM downloads on first use and runs locally. Each script sends three questions and their retrieved passages to OpenAI.

```bash
uv run 03.1-build-full-rag-flow/faiss_rag.py
uv run --extra pinecone 03.1-build-full-rag-flow/pinecone_rag.py
```

The Pinecone script creates or reuses a managed index named `rag-library-minilm` in AWS `us-east-1`.
It uploads the example text and vectors. Delete the demo index in the Pinecone console when finished to release resources.

## Follow one question through the code

1. **Load and chunk.** [common.py](common.py) uses LangChain’s `RecursiveCharacterTextSplitter` with a 160-character limit and up to 30 characters of overlap. Each topic fits in one chunk here. The notebook shows how a longer paragraph splits.
2. **Embed.** MiniLM converts each chunk into a normalized vector of 384 numbers.
3. **Index.** [FAISS](faiss_rag.py) adds the vectors to a local index. [Pinecone](pinecone_rag.py) stores each vector with its ID and text.
4. **Retrieve.** Embed the question with the same model and find the two closest passages by cosine similarity.
5. **Generate.** The shared prompt gives GPT-4o mini the question and those passages. It asks the model to say when the guide lacks an answer.

| Question | Evidence to look for | Expected answer |
|---|---|---|
| When does the library close on Saturdays? | Opening hours | 2 pm |
| How long can I borrow a book, including one renewal? | Borrowing and renewals | 21 + 14 = 35 days if nobody has reserved it |
| Does the library have free parking? | No passage mentions parking | The guide does not say. |

**Try changing `TOP_K` to 1 in [common.py](common.py).** The renewal question needs two passages.
With only one, the model loses part of the calculation. The parking question shows that even a close match can lack the answer.

## How LCEL connects the steps

Both scripts use **LangChain Expression Language (LCEL)** in [common.py](common.py). Each store supplies a `retrieve(question)` function. The chain keeps the question, retrieves the passages, then runs `prompt | llm | StrOutputParser()` to produce the answer text.

In [notebook step 10](full_rag.ipynb), compare the direct calls with `chain.invoke(question)`. Inspect `result["context"]` to see the evidence behind `result["answer"]`.

## Choosing a store

| Approach | Where the data lives | When to choose it |
|---|---|---|
| FAISS | The script saves and reloads `library.faiss`. Python maps row numbers to chunks. | Local experiments or a single application where you manage the index files and text. |
| Pinecone | A hosted index keeps vectors and text together across runs. Searches use the network. | Multiple application instances need the same persistent index and managed infrastructure. |
| In-memory vector store (later lesson) | A temporary collection of vectors and text disappears when the process exits. | Small tests or short sessions where rebuilding is cheap. |

Both scripts repeat indexing so you can follow the whole flow. A deployed application can index when documents change and reuse the index for many questions.

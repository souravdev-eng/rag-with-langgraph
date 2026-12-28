"""The data, embedding model and answer prompt are identical in both demos."""

from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

QUESTIONS = [
    "When does the library close on Saturdays?",
    "How long can I borrow a book, including one renewal?",
    "Does the library have free parking?",
]
TOP_K = 2


def load_chunks():
    text = Path(__file__).with_name("library.txt").read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=160, chunk_overlap=30)
    return splitter.split_text(text)


def embed_chunks(chunks):
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vectors = model.encode(chunks, normalize_embeddings=True)
    print(f"Embedded {len(chunks)} chunks into {vectors.shape[1]} dimensions.")
    return model, vectors


def build_rag_chain(retrieve):
    # The question goes to both branches. Only the context branch searches.
    inputs = RunnableParallel(
        question=RunnablePassthrough(),
        context=RunnableLambda(retrieve) | RunnableLambda("\n".join),
    )
    instructions = (
        "Answer briefly using only the passages. If they lack the answer, "
        "say 'The guide does not say.'"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", instructions),
        ("human", "Passages:\n{context}\n\nQuestion: {question}"),
    ])
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    generate = prompt | llm | StrOutputParser()
    return inputs | RunnablePassthrough.assign(answer=generate)


def run_questions(chain):
    for question in QUESTIONS:
        result = chain.invoke(question)
        print(f"\nQuestion: {question}\nRetrieved passages:\n{result['context']}")
        print(f"Answer: {result['answer']}")

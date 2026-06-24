import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_ollama import OllamaEmbeddings, ChatOllama

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "pdf_collection"


def get_embeddings():
    return OllamaEmbeddings(model="nomic-embed-text")


def get_llm():
    return ChatOllama(model="qwen2.5:3b")


def load_pdf_pages(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    return pages


def split_documents(pages):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(pages)
    return chunks


def create_vector_store_from_pdf(pdf_path: str):
    pages = load_pdf_pages(pdf_path)
    chunks = split_documents(pages)

    embeddings = get_embeddings()

    # connect to qdrant
    client = QdrantClient(url=QDRANT_URL)

    # recreate collection each time for simplicity
    # if you want to keep old PDFs too, later we can improve it
    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME
    )

    return vector_store, len(pages), len(chunks)


def get_retriever():
    embeddings = get_embeddings()

    retriever_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        url=QDRANT_URL
    )

    return retriever_store


def ask_pdf(question: str):
    retriever = get_retriever()
    docs = retriever.similarity_search(question, k=4)

    context = "\n\n".join([doc.page_content for doc in docs])

    llm = get_llm()

    prompt = f"""
You are a helpful PDF question-answering assistant.

Answer the user's question only using the context below.
If the answer is not present in the context, say:
"I could not find that in the uploaded PDF."

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    answer = response.content if hasattr(response, "content") else str(response)

    return answer, docs
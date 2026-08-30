from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from config import (
    STATIC_DIR,
    PERSIST_DIR,
    OLLAMA_BASE_URL,
    OLLAMA_EMBEDDING_MODEL,
    PERSIST_DIR,
)

embeddings = OllamaEmbeddings(
    base_url=OLLAMA_BASE_URL,
    model=OLLAMA_EMBEDDING_MODEL,
)

COLLECTION_NAME = "documents"


def get_vectorstore(persist_dir: Path = PERSIST_DIR) -> Chroma:
    """Open (or create) the Chroma vector store at persist_dir."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )


def load_pdf(file_path: Path) -> list:
    """
    Load a PDF file and return its pages as a list of documents.

    Args:
        file_path (Path): The path to the PDF file.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    try:
        loader = PyPDFLoader(str(file_path))
        documents = loader.load()
        return documents
    except Exception as e:
        print(f"Error loading PDF: {e}")
        raise


def split_docs(docs: list, chunk_size: int = 100, chunk_overlap: int = 20) -> list:
    """
    Split the given documents into chunks.

    Args:
        docs (list): The list of documents to be split.
        chunk_size (int): The maximum size of each chunk.
        chunk_overlap (int): The number of overlapping characters between chunks.
    """
    separators = ["\n\n", "\n", "。", "、", " ", ""]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=separators,
    )
    split_docs = text_splitter.split_documents(docs)
    return split_docs


def index_docs(chunks: list[Document], persist_dir: Path = PERSIST_DIR):
    """Index documents from the STATIC_DIR and store them in the Chroma vector store."""

    if not chunks:
        raise ValueError("No documents to index. Please provide valid documents.")

    vectorstore = get_vectorstore(persist_dir)

    # Error fix
    # Error: WinError 32
    try:
        vectorstore.delete_collection()
    except Exception as e:
        print(f"Could not delete existing collection: {e}")
    vectorstore = get_vectorstore(persist_dir)

    vectorstore.add_documents(chunks)
    return vectorstore


def search_documents(query: str, persist_dir: Path = PERSIST_DIR, k: int = 3):
    """Search for documents in the Chroma vector store based on a query."""
    vectorstore = get_vectorstore(persist_dir)

    # Perform the similarity search with score information
    results = vectorstore.similarity_search_with_score(query, k=k)

    return results


if __name__ == "__main__":
    # Example Usage
    file_name: str = "langchain-sample.pdf"
    pdf_path = STATIC_DIR / file_name
    documents = load_pdf(pdf_path)
    chunks = split_docs(documents, chunk_size=500, chunk_overlap=50)

    index_docs(chunks)

    search_word = input("Enter a search word: ")

    results = search_documents(search_word, k=3)
    for index, (doc, score) in enumerate(results):
        print(f"Result {index + 1}")
        print(f"Content: {doc.page_content}")
        print(f"Metadata: {doc.metadata}")
        print(f"Score: {score}")

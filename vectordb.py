# vectordb.py
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

VECTOR_DB_DIR = "./chroma_db"  
COLLECTION_NAME = "document_chunks"

def create_vectordb_from_docs(docs, embedding_model: str) -> Chroma: 
    """
    Creates a new Chroma vector database from documents and persists it.
    """
    print(f" Creating embeddings with model: {embedding_model}")
    embedding_function = HuggingFaceEmbeddings(
        model_name=embedding_model
    )
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embedding_function,
        persist_directory=VECTOR_DB_DIR, 
        collection_name=COLLECTION_NAME, 
    )
    print(" Vector database created and saved.")
    return vectordb

def load_existing_vectordb(embedding_model: str) -> Chroma:
    """
    Loads an existing Chroma vector database from disk.
    """
    print(" Loading existing vector database from disk.")
    embedding_function = HuggingFaceEmbeddings(
        model_name=embedding_model
    )
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embedding_function,
    )
    return vectordb
# vectordb.py  (LangChain v0.3.27)

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config import API_KEY

VECTOR_DB_DIR = "./chroma_db"  
COLLECTION_NAME = "document_chunks"  # ye hum 

def create_vectordb_from_docs(docs, embedding_model: str) -> Chroma: 
    """
    Creates a new Chroma vector database from documents and persists it.
    """
    print(f"🧠 Creating embeddings with model: {embedding_model}")
    embedding_function = GoogleGenerativeAIEmbeddings(google_api_key=API_KEY, model=embedding_model)
    
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embedding_function,
        persist_directory=VECTOR_DB_DIR, # ye hum log ko ye batata hai ki database kaha save karna hai
        collection_name=COLLECTION_NAME, # ye hum log ko ye batata hai ki collection ka naam kya hoga
    )
    print("✅ Vector database created and saved.")
    return vectordb

def load_existing_vectordb(embedding_model: str) -> Chroma:
    """
    Loads an existing Chroma vector database from disk.
    """
    print("✅ Loading existing vector database from disk.")
    embedding_function = GoogleGenerativeAIEmbeddings(google_api_key=API_KEY, model=embedding_model)
    
    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embedding_function,
    )
    return vectordb

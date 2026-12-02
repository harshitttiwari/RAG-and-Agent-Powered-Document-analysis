# vectordb.py
import re
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

VECTOR_DB_DIR = "./chroma_db"  
COLLECTION_NAME = "document_chunks"
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    """Tokenizes text into lowercase alphanumeric terms for BM25."""
    return re.findall(r"\w+", text.lower())


def hybrid_rerank_search(
    vectordb: Chroma,
    query: str,
    k: int = 5,
    bm25: BM25Okapi = None,
    docs: list = None,
    reranker: CrossEncoder = None,
    fetch_k: int = 20,
    vector_weight: float = 0.5,
) -> list:
    """
    Retrieves candidate chunks via Vector + BM25 RRF (if bm25/docs provided),
    then optionally reranks candidates with a CrossEncoder down to top k.
    """
    candidate_k = fetch_k if reranker is not None else k
    vec_docs = vectordb.similarity_search(query, k=candidate_k)

    if bm25 is not None and docs:
        bm25_weight = 1.0 - vector_weight
        scores_bm25 = bm25.get_scores(tokenize(query))
        top_bm25_idx = sorted(
            range(len(scores_bm25)), key=lambda i: scores_bm25[i], reverse=True
        )[:candidate_k]
        bm25_docs = [docs[i] for i in top_bm25_idx]

        fused = {}
        doc_map = {}
        for rank, doc in enumerate(vec_docs, start=1):
            key = (doc.metadata.get("page"), doc.page_content)
            doc_map[key] = doc
            fused[key] = fused.get(key, 0.0) + vector_weight / (60 + rank)

        for rank, doc in enumerate(bm25_docs, start=1):
            key = (doc.metadata.get("page"), doc.page_content)
            doc_map[key] = doc
            fused[key] = fused.get(key, 0.0) + bm25_weight / (60 + rank)

        ranked_keys = sorted(fused.keys(), key=lambda key: fused[key], reverse=True)[:candidate_k]
        candidates = [doc_map[key] for key in ranked_keys]
    else:
        candidates = vec_docs

    if reranker is not None and candidates:
        pairs = [(query, d.page_content) for d in candidates]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[:k]]

    return candidates[:k]


class HybridRerankRetriever:
    """Retriever combining Chroma vector search, BM25 (RRF), and CrossEncoder reranking."""

    def __init__(
        self,
        vectordb: Chroma,
        docs: list = None,
        k: int = 5,
        fetch_k: int = 20,
        rerank_model: str = DEFAULT_RERANK_MODEL,
    ):
        self.vectordb = vectordb
        self.docs = docs
        self.k = k
        self.fetch_k = fetch_k
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in docs]) if docs else None
        self.reranker = CrossEncoder(rerank_model) if rerank_model else None

    def invoke(self, query: str) -> list:
        return hybrid_rerank_search(
            vectordb=self.vectordb,
            query=query,
            k=self.k,
            bm25=self.bm25,
            docs=self.docs,
            reranker=self.reranker,
            fetch_k=self.fetch_k,
        )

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

# tune_chunk.py
"""
Grid-search hyperparameter tuner for PDF chunking (chunk_size, chunk_overlap, k)
evaluated against 22 grounded + noisy queries on laws.pdf.
Uses an in-memory Chroma instance so ./chroma_db is never modified.
"""
import argparse
import math
import time
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from vectordb import DEFAULT_RERANK_MODEL, hybrid_rerank_search, tokenize

PDF_PATH = "laws.pdf"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# Hyperparameter grid
CHUNK_SIZES = [500, 800, 1000, 1200, 1500]
CHUNK_OVERLAPS = [100, 200, 300]
TOP_K_VALUES = [3, 5]

# 22 ground-truth queries from laws.pdf (mix of clean, paraphrased, and noisy/typo queries)
# page is 0-indexed (matches PyMuPDF4LLMLoader metadata["page"])
EVAL_DATASET = [
    # --- Clean / direct factual queries ---
    {
        "query": "What is the Supreme Court case number and term for Google v. Oracle?",
        "expected_pages": [0, 4],
        "expected_keywords": ["18–956", "18-956", "october term, 2020"],
    },
    {
        "query": "How much revenue did Android sales produce as of 2015?",
        "expected_pages": [12],
        "expected_keywords": ["42 billion"],
    },
    {
        "query": "In what year did Oracle Corporation acquire Sun?",
        "expected_pages": [12],
        "expected_keywords": ["2010"],
    },
    {
        "query": "How many Java API packages did Oracle allege Google copied?",
        "expected_pages": [12],
        "expected_keywords": ["37 packages"],
    },
    {
        "query": "What does 17 U.S.C. section 102(b) exclude from copyright protection?",
        "expected_pages": [16],
        "expected_keywords": ["102(b)", "principle, or discovery", "ideas"],
    },
    {
        "query": "What is a method call in the Sun Java API, and what example package is given?",
        "expected_pages": [8, 25],
        "expected_keywords": ["method call", "java.lang"],
    },
    {
        "query": "What three components does the Appendix say the Android software platform includes?",
        "expected_pages": [40],
        "expected_keywords": ["operating system", "core libraries", "virtual machine"],
    },
    {
        "query": "Approximately how many methods were in the Java 2 Platform Standard Edition library?",
        "expected_pages": [45],
        "expected_keywords": ["30,000 methods"],
    },
    {
        "query": "Under which Federal Rule of Civil Procedure did Justice Thomas analyze the jury verdict?",
        "expected_pages": [50],
        "expected_keywords": ["50(b)"],
    },
    {
        "query": "Which case did Justice Thomas cite regarding licensing potential markets for a book author?",
        "expected_pages": [55],
        "expected_keywords": ["campbell", "acuff-rose"],
    },
    # --- Paraphrased / noisy / typo queries ---
    {
        "query": "why cant copyright protect ideas only expression sheldon case",
        "expected_pages": [16],
        "expected_keywords": ["sheldon", "expression"],
    },
    {
        "query": "andorid revnue 2015 billion dolars",
        "expected_pages": [12],
        "expected_keywords": ["42 billion"],
    },
    {
        "query": "does syllabus count as part of supreme court opinion detroit timber",
        "expected_pages": [0],
        "expected_keywords": ["detroit timber", "no part of the opinion"],
    },
    {
        "query": "what did microsoft and 83 computer scientists say in amici briefs",
        "expected_pages": [30],
        "expected_keywords": ["microsoft", "83 computer scientists"],
    },
    {
        "query": "smartphones vs feature phones sun business challenges",
        "expected_pages": [35],
        "expected_keywords": ["feature phones", "smartphones"],
    },
    {
        "query": "what is declaring code vs implementing code google wrote",
        "expected_pages": [25],
        "expected_keywords": ["implementing programs", "method call"],
    },
    {
        "query": "why fair use wont hurt copyright protection for programmers investment",
        "expected_pages": [2],
        "expected_keywords": ["investment of users", "fair use"],
    },
    {
        "query": "justice thomas dissent verbatim copying heart of oracle work harper",
        "expected_pages": [60],
        "expected_keywords": ["verbatim", "harper", "focal points"],
    },
    {
        "query": "how oracle made money charging manufacturers fee for java devices",
        "expected_pages": [45],
        "expected_keywords": ["charging manufacturers", "fee"],
    },
    {
        "query": "software platform diagram appendix A computer system",
        "expected_pages": [40],
        "expected_keywords": ["computer system diagram", "software platform"],
    },
    {
        "query": "mixed question of fact and law fair use jury finding",
        "expected_pages": [50],
        "expected_keywords": ["mixed question of fact and law"],
    },
    {
        "query": "distinguish expressive and functional features computer code fair use purpose",
        "expected_pages": [20],
        "expected_keywords": ["expressive and functional", "context-based"],
    },
]

def is_hit(doc, item) -> bool:
    """Strict hit check: chunk must come from an expected page AND contain an expected keyword."""
    page = doc.metadata.get("page")
    text = doc.page_content.lower()
    page_ok = page in item["expected_pages"]
    kw_ok = any(kw.lower() in text for kw in item["expected_keywords"])
    return page_ok and kw_ok

def evaluate_config(
    raw_docs,
    embeddings,
    chunk_size: int,
    chunk_overlap: int,
    max_k: int,
    use_hybrid: bool = False,
    reranker: CrossEncoder = None,
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(raw_docs)

    client = chromadb.EphemeralClient()
    collection_name = f"tune_{chunk_size}_{chunk_overlap}"
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=client,
        collection_name=collection_name,
    )
    bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks]) if use_hybrid else None

    hits_at_k = {k: 0 for k in TOP_K_VALUES}
    reciprocal_ranks = []
    precisions_at_5 = []
    ndcgs_at_5 = []

    for item in EVAL_DATASET:
        results = hybrid_rerank_search(
            vectordb=vectordb,
            query=item["query"],
            k=max_k,
            bm25=bm25,
            docs=chunks if use_hybrid else None,
            reranker=reranker,
        )
        rels = [1 if is_hit(doc, item) else 0 for doc in results[:5]]
        first_rank = next((idx for idx, r in enumerate(rels, start=1) if r == 1), None)

        for k in TOP_K_VALUES:
            if first_rank is not None and first_rank <= k:
                hits_at_k[k] += 1
        reciprocal_ranks.append(1.0 / first_rank if first_rank is not None else 0.0)

        num_rel = sum(rels)
        precisions_at_5.append(num_rel / 5.0)
        if num_rel > 0:
            dcg = sum(r / math.log2(idx + 1) for idx, r in enumerate(rels, start=1))
            idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, num_rel + 1))
            ndcgs_at_5.append(dcg / idcg)
        else:
            ndcgs_at_5.append(0.0)

    client.delete_collection(collection_name)

    n = len(EVAL_DATASET)
    metrics = {f"hit@{k}": hits_at_k[k] / n for k in TOP_K_VALUES}
    metrics["mrr"] = sum(reciprocal_ranks) / n
    metrics["precision@5"] = sum(precisions_at_5) / n
    metrics["ndcg@5"] = sum(ndcgs_at_5) / n
    metrics["num_chunks"] = len(chunks)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Grid-search chunking & embedding tuner.")
    parser.add_argument("--model", type=str, default=DEFAULT_EMBEDDING_MODEL, help="HuggingFace embedding model name.")
    parser.add_argument("--quick", action="store_true", help="Only test 1000/200 and 1000/300.")
    parser.add_argument("--no-hybrid", action="store_true", help="Disable BM25 + Vector hybrid search (use Vector-only).")
    parser.add_argument("--no-rerank", action="store_true", help="Disable CrossEncoder reranking.")
    args = parser.parse_args()

    use_hybrid = not args.no_hybrid
    use_rerank = not args.no_rerank

    t0 = time.time()
    print(f"Loading {PDF_PATH} once with PyMuPDF4LLMLoader...")
    raw_docs = PyMuPDF4LLMLoader(PDF_PATH).load()
    print(f"Loaded {len(raw_docs)} pages in {time.time() - t0:.1f}s")

    print(f"Loading embeddings: {args.model}...")
    embeddings = HuggingFaceEmbeddings(model_name=args.model)

    reranker = None
    if use_rerank:
        print(f"Loading reranker: {DEFAULT_RERANK_MODEL}...")
        reranker = CrossEncoder(DEFAULT_RERANK_MODEL)

    max_k = max(TOP_K_VALUES)
    results = []
    configs = [(1200, 100), (1000, 300)] if args.quick else [
        (s, o) for s in CHUNK_SIZES for o in CHUNK_OVERLAPS if o < s
    ]

    mode = "Hybrid (BM25 + Vector)" if use_hybrid else "Vector-only"
    if use_rerank:
        mode += " + CrossEncoder Rerank"
    print(f"\nRunning Grid Search [{mode}]...")
    for chunk_size, chunk_overlap in configs:
        m = evaluate_config(
            raw_docs, embeddings, chunk_size, chunk_overlap, max_k,
            use_hybrid=use_hybrid, reranker=reranker,
        )
        results.append((chunk_size, chunk_overlap, m))
        print(
            f"  size={chunk_size:4d} overlap={chunk_overlap:3d} "
            f"chunks={m['num_chunks']:4d} | "
            f"Hit@3={m['hit@3']:.3f} Hit@5={m['hit@5']:.3f} "
            f"MRR={m['mrr']:.3f} P@5={m['precision@5']:.3f} NDCG@5={m['ndcg@5']:.3f}"
        )

    results.sort(key=lambda x: (x[2]["mrr"], x[2]["ndcg@5"], x[2]["hit@5"]), reverse=True)
    best_size, best_overlap, best_m = results[0]

    print("\n=== BEST CONFIG (ranked by MRR, then NDCG@5) ===")
    print(
        f"chunk_size={best_size}, chunk_overlap={best_overlap} | "
        f"chunks={best_m['num_chunks']} | "
        f"Hit@3={best_m['hit@3']:.1%}, Hit@5={best_m['hit@5']:.1%}, "
        f"MRR={best_m['mrr']:.3f}, P@5={best_m['precision@5']:.3f}, NDCG@5={best_m['ndcg@5']:.3f}"
    )


if __name__ == "__main__":
    main()

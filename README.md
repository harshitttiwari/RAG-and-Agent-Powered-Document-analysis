# 🤖 RAG & Agent-Powered Document Analysis System

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-v1.5%2B-green.svg)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/LLM-Groq%20GPT--OSS--120B-orange.svg)](https://console.groq.com/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-Chroma-purple.svg)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

An end-to-end, production-grade **Retrieval-Augmented Generation (RAG)** and **Tool-Routing Agent** system built on **LangChain v1** and **Groq (`openai/gpt-oss-120b`)**. It combines Markdown-aware PDF ingestion, legal section tagging, **Hybrid Search (BM25 + Dense Vector RRF)**, **Cross-Encoder Reranking**, grounded `[Page X | Section]` citations, structured follow-up generation, and SHA-256 fingerprint caching.

---

## 🌟 Key Features

- 📄 **Markdown-Aware PDF Ingestion & Section Tagging (`pdf_loader.py`)**:
  - Uses `PyMuPDF4LLMLoader` (`langchain-pymupdf4llm`) to extract complex multi-column PDFs and tables into clean Markdown.
  - Automatically normalizes pages to **1-indexed** and tags each chunk with its document `section` (`Syllabus`, `Majority Opinion`, `Appendix`, `Dissent`) to prevent majority/dissent conflation.
  - Tuned chunking via grid search: `CHUNK_SIZE = 1200`, `CHUNK_OVERLAP = 100`.
- 🔍 **Hybrid + Cross-Encoder Rerank Retrieval (`vectordb.py`)**:
  - Embeds locally with `BAAI/bge-base-en-v1.5` into persistent ChromaDB.
  - Fuses **Dense Vector Search** + **BM25 Lexical Search** via **Reciprocal Rank Fusion (RRF)** (`fetch_k=20`), then reranks with `cross-encoder/ms-marco-MiniLM-L-6-v2` to keep the top `k=7` chunks.
- ⚡ **Smart SHA-256 Fingerprint Caching (`cache_handler.py`)**:
  - Hashes PDF file bytes + chunk size + overlap + embedding model.
  - Skips re-embedding on unchanged runs and automatically clears stale `./chroma_db` on cache miss.
- 🔀 **Document-First Tool Router (`agent_tools.py`)**:
  - Uses `llm.bind_tools(...)` with a strict document-first system prompt to route between:
    - **`Document_QA_System`**: Primary authority for document, statutory, case, and numerical queries.
    - **`web_search`** (`@tool` powered by `ddgs`): Live web search synthesis for current events or out-of-scope queries.
- 💬 **Grounded QA & Token-Trimmed History (`qa_chain.py`)**:
  - Formats context as `[Page X | Section]` and enforces strict grounding (forbids attributing `Dissent` or `Syllabus` statements to *"The Court"*).
  - Maintains conversation history with `HumanMessage` / `AIMessage`, `MessagesPlaceholder`, and `trim_messages` (zero extra summarization LLM calls).
- ❓ **Structured Auto-Questioner (`auto_questioner.py`)**:
  - Uses Pydantic `llm.with_structured_output(...)` to resolve follow-up intent + rewrite standalone queries in a single call (`IntentResult`), and generates concise follow-up questions (`FollowUpQuestion`, max 25 words).
- 📊 **Chunking & Retrieval Tuner (`tune_chunk.py`)**:
  - Local, zero-API-cost grid search evaluating `Hit@3`, `Hit@5`, `MRR`, `Precision@5`, and `NDCG@5`.

---

## 📈 Retrieval Benchmark (`laws.pdf`, 22-Query Grid Search)

| Stage | Config | `Hit@3` | `Hit@5` | `MRR` | `NDCG@5` |
|---|---|---:|---:|---:|---:|
| Baseline (`all-MiniLM-L6-v2`, Vector-only) | `1000 / 200` | 59.1% | 68.2% | 0.508 | — |
| Step 1 (`BAAI/bge-base-en-v1.5`, Vector-only) | `1000 / 200` | 63.6% | 72.7% | 0.536 | — |
| Step 2 (`BAAI/bge-base-en-v1.5` + BM25 Hybrid) | `1000 / 200` | 72.7% | 86.4% | 0.625 | — |
| **Step 3 (+ CrossEncoder Rerank, Tuned)** | **`1200 / 100`** | **86.4%** | **95.5%** | **0.821** | **0.847** |

---

## 🏗️ Architecture & Data Flow

```text
                      +-----------------------------+
                      |     User Prompt / Query     |
                      +-----------------------------+
                                     |
                                     v
                      +-----------------------------+
                      |  Auto-Questioner (Pydantic) |
                      |   resolve_follow_up()       |
                      +-----------------------------+
                                     |
                                     v
                      +-----------------------------+
                      |   Groq Tool Router Agent    |
                      |   (llm.bind_tools + prompt) |
                      +-----------------------------+
                                /           \
                               /             \
         (Document Intent)    /               \    (Web / Live Info)
                             v                 v
           +-----------------------+     +-----------------------+
           |  Document_QA_System   |     |   web_search (@tool)  |
           +-----------------------+     +-----------------------+
           | - Chroma (BGE-base)   |     | - ddgs Web Search     |
           | - BM25 + RRF (k=20)   |     | - Groq Synthesis      |
           | - CrossEncoder (k=7)  |     +-----------------------+
           | - [Page X | Section]  |                 |
           +-----------------------+                 |
                       |                             |
                       v                             |
           +-----------------------+                 |
           |  Follow-Up Generator  |                 |
           |  (FollowUpQuestion)   |                 |
           +-----------------------+                 |
                       |                             |
                       +--------------+--------------+
                                      |
                                      v
                       +-----------------------------+
                       |   Formatted Agent Output    |
                       +-----------------------------+
```

---

## 📁 Project Structure

```text
document_analysis/
├── app.py                 # CLI entry point, cache orchestration, and interactive Q&A loop
├── agent_tools.py         # Document-first bind_tools router & @tool web search (ddgs)
├── qa_chain.py            # Grounded RAG chain, [Page X | Section] formatting & trim_messages history
├── auto_questioner.py     # Structured-output intent resolver & follow-up generator
├── vectordb.py            # ChromaDB + BM25 RRF + CrossEncoder HybridRerankRetriever
├── pdf_loader.py          # PyMuPDF4LLMLoader, 1-based page & section tagging, chunk splitting
├── cache_handler.py       # SHA-256 fingerprint generation & cache validation
├── llm_config.py          # Groq LLM initialization (openai/gpt-oss-120b & openai/gpt-oss-20b)
├── tune_chunk.py          # Local retrieval grid-search tuner (Hit@k, MRR, P@5, NDCG@5)
├── laws.pdf               # Default sample PDF (Google LLC v. Oracle America, Inc.)
├── cache_master.json      # Cached fingerprint metadata
├── chroma_db/             # Persistent local Chroma vector database
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (GROQ_API_KEY)
└── README.md              # Project documentation
```

---

## 🛠️ Tech Stack

| Component | Package / Model | Role |
| :--- | :--- | :--- |
| **LLM Engine** | `langchain-groq` (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`) | Ultra-low-latency reasoning, routing, & structured output |
| **Orchestration** | `langchain` / `langchain-core` (v1.x) | LCEL chains, `@tool`, `bind_tools`, `trim_messages` |
| **Embeddings** | `langchain-huggingface` (`BAAI/bge-base-en-v1.5`) | Local 768-dim dense embeddings |
| **Lexical & Rerank** | `rank-bm25` + `sentence-transformers` (`ms-marco-MiniLM-L-6-v2`) | BM25 RRF fusion & Cross-Encoder reranking |
| **Vector DB** | `langchain-chroma` / `chromadb` | Persistent local vector store |
| **PDF Loader** | `langchain-pymupdf4llm` (`PyMuPDF4LLMLoader`) | Layout-aware PDF-to-Markdown extraction |
| **Web Search** | `ddgs` | Live DuckDuckGo search |

---

## ⚙️ Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure `.env`
Create a `.env` file in the project root with your [Groq API Key](https://console.groq.com/keys):
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the App
```bash
# Run with default document (laws.pdf)
python app.py

# Run with a custom PDF
python app.py --pdf path/to/your_document.pdf

# Force full vector DB rebuild (recommended once after metadata/chunk updates)
python app.py --rebuild
```

### 4. Tune Chunking Locally (Optional, Zero API Calls)
```bash
python tune_chunk.py --quick
# Or full grid search:
python tune_chunk.py
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

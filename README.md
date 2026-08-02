# 🤖 RAG & Agent-Powered Document Analysis System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-v0.3-green.svg)](https://www.langchain.com/)
[![Google Gemini](https://img.shields.io/badge/Model-Gemini%202.5%20Flash-orange.svg)](https://ai.google.dev/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-Chroma-purple.svg)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

An end-to-end, intelligent document Q&A and analysis platform that combines **Retrieval-Augmented Generation (RAG)** with an **Autonomous LLM Router Agent**. The system dynamically routes user questions between local document vector search and live web search using **Google Gemini Function Calling**, maintains multi-turn conversation memory, automatically generates follow-up questions, and implements smart SHA-256 fingerprint caching.

---

## 🌟 Key Features

- 📄 **PDF Loading & Semantic Chunking**: Loads PDF documents using `PyPDFLoader` and splits them into semantically cohesive text chunks using `RecursiveCharacterTextSplitter`.
- 🧠 **Free Local Embeddings**: Uses HuggingFace's `sentence-transformers/all-MiniLM-L6-v2` model locally for zero-cost, high-performance document embedding.
- 🗄️ **Persistent Chroma Vector DB**: Stores document embeddings locally in ChromaDB for fast vector similarity search ($k=12$).
- ⚡ **Smart SHA-256 Fingerprint Caching**: Calculates a combined hash of document content, chunking configuration, and embedding model. Automatically skips database rebuilding unless document content or settings change.
- 🔀 **Intelligent Tool Router Agent**: Uses **Gemini function calling** (`bind_tools`) to automatically select between:
  - **`Document_QA_System`**: Primary authority for document-specific Q&A.
  - **`DuckDuckGoSearchRun`**: Live web search synthesis for general, real-time, or external topics.
- 💬 **Conversational Memory**: Integrates `ConversationSummaryBufferMemory` to maintain context over long chat sessions without exceeding context windows.
- ❓ **Autonomous Auto-Questioner**:
  - Classifies user intent on follow-ups (`answer_to_follow_up` vs. `new_question`).
  - Rephrases brief user replies (e.g., *"yes"*, *"explain more"*) into complete, standalone search queries.
  - Generates insightful follow-up questions after document answers to encourage deeper exploration.

---

## 🏗️ Architecture & Data Flow

```
                      +-----------------------------+
                      |     User Prompt / Query     |
                      +-----------------------------+
                                     |
                                     v
                      +-----------------------------+
                      |  Auto-Questioner Contextual |
                      |    Intent Classifier &      |
                      |     Query Rephraser         |
                      +-----------------------------+
                                     |
                                     v
                      +-----------------------------+
                      |    Gemini Function Router   |
                      |   (llm.bind_tools Agent)    |
                      +-----------------------------+
                               /           \
                              /             \
        (Document Intent)    /               \    (Web / General Intent)
                            v                 v
          +-----------------------+     +-----------------------+
          |  Document_QA_System   |     | DuckDuckGo Web Search |
          +-----------------------+     +-----------------------+
          | - Vector Similarity   |     | - Live Web Fetching   |
          | - ChromaDB Retrieval  |     | - Gemini Synthesis    |
          | - RAG Chain + Memory  |     +-----------------------+
          +-----------------------+                 |
                      |                             |
                      v                             |
          +-----------------------+                 |
          |  Follow-Up Generator  |                 |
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

```
document_analysis/
├── app.py                 # CLI entry point, agent loop, and Q&A orchestration
├── agent_tools.py         # Gemini Function Calling Router & Web Search synthesis
├── qa_chain.py            # Conversational RAG chain & Summary Buffer Memory
├── auto_questioner.py     # Follow-up generation, intent classification & query rephrasing
├── vectordb.py            # ChromaDB vector store creation and loading
├── pdf_loader.py          # PDF document loading & recursive character splitting
├── cache_handler.py       # SHA-256 fingerprint generation & cache validation
├── llm_config.py          # Google Gemini LLM initialization (gemini-2.5-flash)
├── laws.pdf               # Default sample PDF document (Google v. Oracle legal opinion)
├── cache_master.json      # Single source of truth for cache metadata fingerprint
├── chroma_db/             # Local Chroma vector database storage directory
├── requirements.txt       # Python dependencies
├── .env                   # Environment variables (API Keys)
└── README.md              # Project documentation
```

---

## 🛠️ Tech Stack & Dependencies

| Component | Technology / Library | Description |
| :--- | :--- | :--- |
| **LLM Engine** | `langchain-google-genai` | Google Gemini 2.5 Flash (`gemini-2.5-flash`) |
| **Orchestration** | `langchain` / `langchain-core` | Chain composition & tool binding |
| **Embeddings** | `langchain-huggingface` | `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector DB** | `langchain-chroma` / `chromadb` | Local persistent vector storage |
| **Document Loader** | `pypdf` / `PyPDFLoader` | PDF parsing and document extraction |
| **Text Splitter** | `RecursiveCharacterTextSplitter` | Text chunking (1000 tokens, 200 overlap) |
| **Web Search** | `duckduckgo-search` | Live internet search capability |
| **Environment** | `python-dotenv` | Secure API key management |

---

## ⚙️ Prerequisites & Setup

### 1. Prerequisites
- Python **3.10+**
- Google Gemini API Key (Get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey))

### 2. Clone & Install Dependencies
```bash
git clone https://github.com/harshitttiwari/RAG-and-Agent-Powered-Document-analysis.git
cd RAG-and-Agent-Powered-Document-analysis
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory:
```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
```

---

## 🚀 Usage

### Run with Default Document (`laws.pdf`)
```bash
python app.py
```

### Run with a Custom PDF
```bash
python app.py --pdf path/to/your_document.pdf
```

### Force Vector Database Rebuild
If you update your document content or want to re-index from scratch:
```bash
python app.py --rebuild
```
or for a custom PDF:
```bash
python app.py --pdf custom_doc.pdf --rebuild
```

---

## 💡 Detailed Component Overview

### 1. Smart Caching (`cache_handler.py`)
To avoid re-embedding large PDFs on every application startup, the system generates a SHA-256 fingerprint:
$$\text{Fingerprint} = \text{SHA256}(\text{File Bytes}) + \text{SHA256}(\text{Chunk Size} \parallel \text{Overlap} \parallel \text{Embedding Model})$$
If the generated fingerprint matches `cache_master.json` and `./chroma_db` exists, the vector store loads instantly from disk.

### 2. Autonomous Router (`agent_tools.py`)
The system binds `Document_QA_System` and `DuckDuckGoSearchRun` to Gemini using `.bind_tools()`. 
- For queries related to the document topic (e.g., *"What is declaring code?"*), Gemini selects `Document_QA_System`.
- For live or web questions (e.g., *"What are the latest AI news?"*), Gemini calls `duckduckgo_search`. The search results are automatically synthesized by Gemini into a clean, natural response.

### 3. Context & Auto-Questioner (`auto_questioner.py`)
Maintains conversational continuity:
- **Intent Classifier**: Determines if a user prompt is a direct reply to the previous follow-up question or a brand new topic.
- **Contextual Rephraser**: Reconstructs brief user replies (e.g., *"tell me more"*) into explicit, context-rich queries before execution.
- **Follow-Up Generator**: Suggests the next logical exploration question based on the document answer summary.

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
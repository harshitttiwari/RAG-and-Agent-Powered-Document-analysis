# RAG and Agent-Powered Document Analysis System

A sophisticated document analysis and question-answering system that combines **Retrieval-Augmented Generation (RAG)** with **intelligent agent routing** to provide comprehensive answers using both document content and live web search.

## 🚀 Features

- **Document Q&A**: Ask questions about uploaded PDF documents with semantic search
- **Intelligent Agent Routing**: Automatically chooses between document search and web search
- **Conversational AI**: Generates follow-up questions for deeper exploration
- **Smart Caching**: Avoids recomputing embeddings when documents haven't changed
- **Multiple Search Sources**: Integrates SerpAPI, DuckDuckGo, and document retrieval
- **Free Embeddings**: Uses HuggingFace transformers (no API costs)
- **Multi-Query Retrieval**: Generates multiple search queries for better document coverage

## 🏗️ Architecture

### Core Components

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   PDF Loader    │───▶│  Vector Database │───▶│   QA Chain      │
│                 │    │    (Chroma)      │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │                        │
                                ▼                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ Cache Handler   │    │   Embeddings     │    │ Agent Router    │
│                 │    │ (HuggingFace)    │    │                 │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                         │
                                                         ▼
                                               ┌─────────────────┐
                                               │  Web Search     │
                                               │ (SerpAPI/DDG)   │
                                               └─────────────────┘
```

### Technologies Used

- **LangChain**: Orchestrates LLM chains and agent workflows
- **Google Gemini**: Primary language model for chat and reasoning
- **HuggingFace Transformers**: Free sentence embeddings
- **Chroma**: Local vector database for document chunks
- **SerpAPI/DuckDuckGo**: Live web search capabilities
- **PyPDF**: PDF document processing

## 📋 Prerequisites

- Python 3.8+
- Git

## 🔧 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/harshitttiwari/RAG-and-Agent-Powered-Document-analysis.git
   cd RAG-and-Agent-Powered-Document-analysis
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up configuration**:
   - Copy `config.py.example` to `config.py` (if provided)
   - Or create `config.py` with your API keys:
   ```python
   # config.py
   API_KEY = "your_google_api_key_here"
   GROQ_API_KEY = "your_groq_api_key_here"  # Optional
   SERPAPI_KEY = "your_serpapi_key_here"     # Optional
   
   # Document processing settings
   CHUNK_SIZE = 1000
   CHUNK_OVERLAP = 300
   EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
   ```

4. **Get API Keys**:
   - **Google API Key**: Get from [Google AI Studio](https://aistudio.google.com/app/apikey)
   - **SerpAPI Key** (Optional): Get from [SerpAPI](https://serpapi.com/)
   - **Groq API Key** (Optional): Get from [Groq](https://groq.com/)

## 🚀 Usage

### Basic Usage

1. **Run with default PDF**:
   ```bash
   python app.py
   ```

2. **Run with specific PDF**:
   ```bash
   python app.py --pdf your_document.pdf
   ```

3. **Force rebuild vector database**:
   ```bash
   python app.py --rebuild
   ```

### Example Session

```
🔍 System ready. Ask any question about the document or the web.

📝 Your Question (or type 'exit'):
> What is the main topic of this document?

🤖 Agent Answer:
This document appears to be a medical case study discussing...

🤖 Follow-Up Question:
Would you like me to explain any specific medical terms mentioned?

📝 Your Question (or type 'exit'):
> What is machine learning?

🤖 Agent Answer:
[Searches web for current information about machine learning...]

📝 Your Question (or type 'exit'):
> exit
```

## 📁 Project Structure

```
document_analysis/
├── app.py                 # Main application entry point
├── agent_tools.py         # Web search tools and agent initialization
├── auto_questioner.py     # Conversational AI and follow-up generation
├── cache_handler.py       # Smart caching system
├── config.py              # Configuration and API keys
├── llm_config.py          # LLM model configuration
├── pdf_loader.py          # PDF processing and chunking
├── qa_chain.py            # Question-answering chain setup
├── vectordb.py            # Vector database management
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## 🔄 How It Works

1. **Document Processing**:
   - PDF is loaded and split into overlapping chunks
   - Chunks are embedded using HuggingFace sentence transformers
   - Embeddings are stored in a local Chroma vector database

2. **Smart Caching**:
   - System generates fingerprints based on document content and settings
   - Automatically rebuilds only when document or configuration changes

3. **Question Answering**:
   - User question triggers the agent router
   - Agent decides between document search and web search
   - Multi-query retrieval finds relevant document chunks
   - LLM generates comprehensive answers with sources

4. **Conversational Flow**:
   - System generates relevant follow-up questions
   - Tracks conversation context
   - Handles short user replies intelligently

## ⚙️ Configuration

### Embedding Models

You can switch between different embedding models in `config.py`:

```python
# Free options (no API key needed)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Fast, lightweight
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"  # Better quality

# Paid options (require API keys)
EMBEDDING_MODEL = "models/embedding-001"  # Google Gemini embeddings
```

### Document Processing

```python
CHUNK_SIZE = 1000        # Size of text chunks
CHUNK_OVERLAP = 300      # Overlap between chunks
```

## 🛠️ Troubleshooting

### Common Issues

1. **API Quota Exceeded**:
   - Switch to HuggingFace embeddings (free)
   - Wait for quota reset
   - Upgrade API plan

2. **Embedding Dimension Mismatch**:
   ```bash
   python app.py --rebuild
   ```

3. **PDF Loading Issues**:
   - Ensure PDF is not password-protected
   - Check file path and permissions

4. **Module Import Errors**:
   ```bash
   pip install -r requirements.txt
   ```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) for the excellent framework
- [HuggingFace](https://huggingface.co/) for free, high-quality embeddings
- [Chroma](https://www.trychroma.com/) for the vector database
- [Google](https://ai.google.dev/) for the Gemini language models

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/harshitttiwari/RAG-and-Agent-Powered-Document-analysis/issues) page
2. Create a new issue with detailed description
3. Contact: [your-email@example.com]

---

**Built with ❤️ for intelligent document analysis**
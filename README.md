# 🧠 CodeMind

Chat with any GitHub repository using AI. Ask questions about your codebase in natural language and get instant, accurate answers with source citations.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)

## 🎯 Features

- **Intelligent Code Indexing** — AST-based parsing chunks Python/JavaScript at function and class boundaries, preserving semantic context
- **Hybrid Search** — Combines FAISS vector similarity with BM25 keyword matching to catch both semantic and exact matches
- **Smart Reranking** — Cross-encoder reranker scores retrieved chunks by relevance to your specific question
- **Conversation Memory** — Multi-turn chat with full conversation history context
- **Source Citations** — Every answer includes exact file names and line numbers
- **One-Click Deployment** — Paste a GitHub URL and start chatting instantly

## 🏗️ Architecture
User Question
↓
Hybrid Search (Vector + BM25)
↓
Cross-Encoder Reranking
↓
LangChain Agent + Groq LLM
↓
Answer with Citations

**Three-Stage Retrieval Pipeline:**
1. **Vector Search (FAISS)** — Fast semantic similarity using `sentence-transformers`
2. **Keyword Search (BM25)** — Exact match ranking for code terms
3. **Intelligent Reranking** — Cross-encoder model scores final top-5 by relevance

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Git
- API Keys: [Groq](https://console.groq.com/keys) and [GitHub](https://github.com/settings/tokens)

### Installation

```bash
git clone https://github.com/yourusername/CodeMind.git
cd CodeMind
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

Create `.env` file:
GROQ_API_KEY=your_groq_key
GITHUB_TOKEN=your_github_token
HF_TOKEN=your_huggingface_token

### Run

```bash
streamlit run frontend/app.py
```

Open `http://localhost:8501` in your browser.

## 📝 Usage

1. **Paste a GitHub URL** — Enter any public repo
2. **Click "Index Repository"** — Waits ~30-60 seconds
3. **Ask Questions** — Type natural language queries

### Example Questions

- "Where is MongoDB connected?"
- "How does price calculation work?"
- "What does the order route do?"
- "Explain the file structure"
- "Where is authentication handled?"

## 🔧 Technical Details

### Chunking Strategy
- **Python Files** — AST parser extracts functions/classes
- **JavaScript/TypeScript** — Regex-based function detection
- **Fallback** — Line-based chunking (50 lines with 10-line overlap)

### Retrieval Pipeline
- **Vector Embeddings** — `sentence-transformers/all-MiniLM-L6-v2`
- **Vector DB** — FAISS with L2 distance
- **Keyword Ranking** — BM25Okapi
- **Reranking** — `cross-encoder/ms-marco-MiniLM-L-12-v2`
- **LLM** — Groq's `llama-3.3-70b-versatile`

### Performance

| Operation | Time |
|-----------|------|
| Repository Indexing | 30-60 seconds |
| Query Response | 2-4 seconds |
| App Load | <1 second |

## 🎓 What I Learned

- RAG systems and retrieval-augmented generation
- Hybrid search combining semantic and keyword retrieval
- AST parsing for intelligent code chunking
- LangChain orchestration and agent reasoning
- Streamlit deployment with caching


## 🙏 Acknowledgments

- [Groq](https://groq.com) — Fast LLM inference
- [LangChain](https://langchain.com) — LLM orchestration
- [FAISS](https://github.com/facebookresearch/faiss) — Vector search
- [Sentence Transformers](https://www.sbert.net) — Text embeddings

---

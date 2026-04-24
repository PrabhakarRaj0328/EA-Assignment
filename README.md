# RAG Technical Documentation Assistant

**AI/ML Engineer Intern Take-Home Assignment**  
**Express Analytics** | Self-corrective LangGraph RAG Workflow with FastAPI

A production-ready Retrieval-Augmented Generation (RAG) system that answers questions about technical documentation using a **self-corrective LangGraph workflow**. It retrieves relevant chunks, grades their relevance with an LLM, rewrites queries and re-retrieves if needed (with retry limit), and generates cited answers.

## ✨ Key Features

- **LangGraph StateGraph** with nodes: Query Analysis → Retrieval → Document Grading → (conditional) Generation or Rewrite → Fallback
- **Self-corrective loop**: If no relevant documents after grading, rewrites the query (more specific) and retries retrieval (up to `MAX_RETRIES=2`)
- **Document Grading**: LLM evaluates each chunk as "relevant" / "irrelevant" with reasoning (Self-RAG / CRAG inspired)
- **Query Analysis**: LLM rewrites query for better retrieval + classifies type (conceptual / how-to / troubleshooting / api-reference)
- **Citations**: Answers include source filenames and content snippets
- **FastAPI REST API**: `/query`, `/ingest` (files + URLs), `/documents`, `/feedback`
- **Local-first**: Uses `sentence-transformers/all-MiniLM-L6-v2` embeddings + ChromaDB (no paid vector DB)
- **LLM**: Groq `llama-3.3-70b-versatile` (fast + generous free tier) with structured outputs
- **Chunking**: RecursiveCharacterTextSplitter optimized for technical Markdown (headers, code blocks)

## 📁 Project Structure

```
rag-technical-documentation-assistant/
├── app/
│   ├── main.py              # FastAPI app + endpoints + lifespan startup
│   ├── graph.py             # Full LangGraph workflow (nodes, conditional edges, prompts)
│   ├── ingestion.py         # Load → Split → Embed → Store pipeline
│   ├── vectorstore.py       # Chroma singleton + helpers
│   └── models.py            # Pydantic request/response schemas
├── docs/                    # Technical corpus (4 sample MD files included)
│   ├── fastapi_overview.md
│   ├── langgraph_rag_patterns.md
│   ├── pydantic_validation.md
│   └── embeddings_vectorstores.md
├── chroma_db/               # Persistent vector store (auto-created on first run)
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── run.sh                   # Convenience script (optional)
```

## 🚀 Quick Start (Windows + Git Bash)

### 1. Prerequisites
- Python 3.10+
- Groq API key (free at [console.groq.com](https://console.groq.com/keys)) — **strongly recommended**

### 2. Setup

```bash
# Clone your repo
git clone <your-repo-url>
cd rag-technical-documentation-assistant

# Create virtual environment
python -m venv venv

# Activate (Git Bash / Windows)
source venv/Scripts/activate

# Install all dependencies (updated with sentence-transformers)
pip install -r requirements.txt
```

Create your `.env` file:

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY= gsk_...
```

### 3. Initial Ingestion

```bash
python -m app.ingestion
```

You should see:
```
Loaded 4 raw documents
Created 15 chunks
Ingestion complete.
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** in your browser (Swagger UI).

---

## 📡 API Endpoints

### POST `/query` — Ask a question

**Request:**
```json
{
  "question": "How does the document grading node work in this RAG system?"
}
```

**Response (example):**
```json
{
  "answer": "The document grading node evaluates each retrieved chunk as 'relevant' or 'irrelevant' using an LLM...",
  "sources": [...],
  "query_type": "conceptual",
  "retries": 0,
  "confidence": "high"
}
```

### Other Endpoints
- `POST /ingest` — Upload new `.md`/`.txt` files or provide URLs
- `GET /documents` — See indexed documents and stats
- `POST /feedback` — Submit thumbs up/down + comment

---

## 🏗️ Architecture

```mermaid
graph TD
    A[User Question] --> B[Query Analysis<br/>Rewrite + Classify]
    B --> C[Retrieval<br/>ChromaDB]
    C --> D[Document Grading<br/>relevant/irrelevant]
    D --> E{Relevant docs?}
    E -->|Yes| F[Generation<br/>+ Citations]
    E -->|No + retries left| G[Rewrite Query]
    G --> C
    E -->|Max retries| H[Fallback: I don't know]
```

**State tracks**: `retries`, `relevant_documents`, `sources`, `query_type`

---

## 🧠 Design Decisions & Tradeoffs

| Decision              | Choice                              | Why |
|-----------------------|-------------------------------------|-----|
| **LLM**               | Groq `llama-3.3-70b-versatile`     | Fast, free tier, excellent structured output |
| **Embeddings**        | `all-MiniLM-L6-v2` (local)         | Zero cost, good quality for technical docs |
| **Vector DB**         | ChromaDB                           | Simple, persistent, no server needed |
| **Chunking**          | RecursiveCharacterTextSplitter (1000/200) | Best for Markdown (preserves headers & code) |
| **Grading**           | Per-chunk LLM call                 | High precision (Self-RAG style) |

**Chunking Strategy**: Recursive splitter respects `## `, ` ``` `, paragraphs → better semantic chunks than naive splitting.

---

## 🧪 Test Questions (All Should Work)

1. `How does the document grading node work in this RAG system?`
2. `What chunking strategy is used and why?`
3. `Explain FastAPI key features`
4. `How is Pydantic used for validation?`

---

## 📝 Assumptions & Notes

- Groq API key is required (free tier is sufficient).
- Corpus is Markdown-based (easily extendable).
- `MAX_RETRIES = 2` prevents excessive LLM calls.
- Cleaned `chroma_db/` before submission (it will be recreated automatically).

---

## 📄 Deliverables Checklist

- [x] Complete source code
- [x] Working FastAPI with all required endpoints
- [x] Document corpus + ingestion pipeline
- [x] Self-corrective LangGraph workflow with retry tracking
- [x] Comprehensive README with design decisions
- [x] Tested and verified locally

---

**Built for the Express Analytics AI/ML Engineer Intern assignment (April 2026)**

Good luck with your submission!
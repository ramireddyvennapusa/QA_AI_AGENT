# QA_Agent — Hybrid RAG AI System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-blue?logo=postgresql)
![pgvector](https://img.shields.io/badge/pgvector-0.8.2-green)
![LangChain](https://img.shields.io/badge/LangChain-1.2-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-orange)
![Gemini](https://img.shields.io/badge/Gemini-2.0--flash-blue?logo=google)
![License](https://img.shields.io/badge/License-MIT-green)

**A production-level Retrieval-Augmented Generation (RAG) AI system that supports both unstructured documents and structured data — powered by local HuggingFace embeddings, PostgreSQL + pgvector, and the Gemini API.**

</div>

---

## 🧠 What Is QA_Agent?

QA_Agent is a **hybrid AI question-answering system** that can:

- 📄 Answer questions from **documents** (TXT, PDF, DOCX, Markdown)
- 📊 Analyse **structured data** (CSV, Excel) using natural language
- 🔀 **Automatically route** queries to the right engine using Gemini
- 🔍 Use **semantic vector search** (pgvector) for document retrieval
- 🛢️ Use **SQL generation** (Gemini) for data analysis
- 🧩 Orchestrate everything with a **LangGraph workflow**

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────┐
│     LangGraph Workflow              │
│                                     │
│  START → ROUTER → RAG or DATA → END│
└─────────────────────────────────────┘
         │               │
         ▼               ▼
   ┌───────────┐   ┌───────────┐
   │ RAG Agent │   │ SQL Agent │
   └───────────┘   └───────────┘
         │               │
         ▼               ▼
   HuggingFace     Gemini API
   Embeddings      (SQL gen)
         │               │
         ▼               ▼
   pgvector ANN    PostgreSQL
   Search          Table Query
         │               │
         └───────┬───────┘
                 ▼
           Gemini API
         (Final Answer)
```

### Data Flow

**OFFLINE (Ingestion):**
```
data/report.pdf   → Load → Chunk → Embed (HuggingFace) → pgvector (PostgreSQL)
data/sales.csv    → Load → pandas → PostgreSQL table (SQL-queryable)
```

**ONLINE (Query):**
```
"What is RAG?"          → Router → RAG Agent  → Embed → ANN Search → Gemini → Answer
"Total sales by region?"→ Router → SQL Agent  → SQL gen → Execute  → Gemini → Answer
```

---

## 📁 Project Structure

```
QA_Agent/
│
├── data/                          # Place your documents and data files here
│   ├── sample_knowledge.txt       # Sample document for testing
│   └── sales_data.csv             # Sample CSV for testing
│
├── config/
│   └── settings.py                # All config: env vars, constants
│
├── db/
│   ├── connection.py              # PostgreSQL connection factory
│   ├── schema.py                  # pgvector schema + IVFFlat index
│   ├── vector_store.py            # Embedding INSERT + ANN cosine search
│   └── sql_executor.py            # Safe SELECT-only SQL execution
│
├── embeddings/
│   └── embedding_model.py         # HuggingFace all-MiniLM-L6-v2 (local)
│
├── ingestion/
│   ├── doc_loader.py              # TXT / MD / PDF / DOCX loaders
│   ├── data_loader.py             # CSV / Excel → PostgreSQL table
│   ├── splitter.py                # Sliding-window text chunker
│   └── ingest_pipeline.py         # Full offline pipeline orchestrator
│
├── retrieval/
│   ├── retriever.py               # Query → embed → ANN search
│   └── hybrid_retriever.py        # Unified interface for both retrieval paths
│
├── agents/
│   ├── router.py                  # Gemini-powered "rag" / "data" classifier
│   ├── rag_agent.py               # Retrieve chunks → Gemini answer
│   ├── sql_agent.py               # Schema → SQL gen → Execute → Gemini answer
│   └── pandas_agent.py            # In-memory DataFrame analysis
│
├── generation/
│   ├── prompt_builder.py          # 4 prompt templates (RAG/router/SQL/answer)
│   └── generator.py               # Gemini API wrapper
│
├── graph/
│   └── langgraph_flow.py          # LangGraph StateGraph orchestration
│
├── utils/
│   └── logger.py                  # Centralized logging
│
├── .vscode/
│   ├── settings.json              # VS Code venv settings
│   └── launch.json                # F5 run configurations
│
├── main.py                        # Online CLI entry point
├── add_data.py                    # Offline ingestion entry point
├── requirements.txt               # Python dependencies
├── .env                           # API keys & DB credentials (never commit!)
└── .gitignore
```

---

## ⚙️ Tech Stack

| Component | Technology |
|---|---|
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` · 384-dim · 100% local |
| **Vector DB** | PostgreSQL 18 + pgvector · IVFFlat ANN index |
| **LLM** | Gemini 2.0 Flash (routing + SQL gen + answer synthesis) |
| **Workflow** | LangGraph StateGraph with conditional routing |
| **Abstraction** | LangChain |
| **Data** | pandas + psycopg2 |
| **Document Parsing** | pypdf · python-docx · plain text |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- PostgreSQL 18+ with **pgvector extension** installed
- A Gemini API key from [aistudio.google.com](https://aistudio.google.com)

### 1. Clone the Repository

```bash
git clone https://github.com/ramireddyvennapusa/QA_AI_AGENT.git
cd QA_AI_AGENT
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up PostgreSQL Database

In psql or pgAdmin:
```sql
CREATE DATABASE qa_agent_db;
```

pgvector is enabled automatically by the code on first run.

### 5. Configure Environment Variables

Copy and fill in your credentials:
```bash
# Edit the .env file
GEMINI_API_KEY=your_gemini_api_key_here
DB_NAME=qa_agent_db
DB_USER=postgres
DB_PASSWORD=your_postgres_password
DB_HOST=localhost
DB_PORT=5432
```

Get your free Gemini API key at: [aistudio.google.com](https://aistudio.google.com)

### 6. Add Your Data

Place files in the `data/` folder:
- Documents: `.txt` `.md` `.pdf` `.docx`
- Structured data: `.csv` `.xlsx` `.xls`

### 7. Run Ingestion (One-Time)

```bash
python add_data.py
```

This will:
- Enable pgvector extension
- Create the `documents` table + IVFFlat ANN index
- Embed all documents → store in PostgreSQL
- Load CSV/Excel → create SQL-queryable tables

### 8. Start Asking Questions

```bash
# Interactive mode
python main.py

# Single query
python main.py --once "What is RAG?"
python main.py --once "What is the total revenue by category?"
```

---

## 💬 CLI Commands

| Command | Action |
|---|---|
| `your question` | Run full AI pipeline |
| `top 3` | Change retrieval to top-3 chunks |
| `clear` | Clear terminal screen |
| `help` | Show help menu |
| `exit` / `quit` | Quit |

---

## 🔍 Example Queries

**Document Questions (RAG path):**
```
What is Retrieval-Augmented Generation?
How does pgvector work?
What is the IVFFlat index?
What is sentence-transformers?
```

**Data Questions (SQL path):**
```
What is the total revenue by category?
Which product sold the most units?
What is the average unit price?
Show me sales from the North region.
```

---

## 📊 Gemini API Usage Per Query

| Query Type | API Calls | Input Tokens | Output Tokens |
|---|---|---|---|
| Document (RAG) | 2 | ~870 | ~200 |
| Data (SQL) | 3 | ~431 | ~250 |

**Free tier:** 1,500 requests/day · 1M tokens/day → supports **750+ queries/day** for free.

---

## 🔐 Security

- `.env` is listed in `.gitignore` — **credentials are never committed**
- SQL executor only allows `SELECT` statements — **no database mutation**
- Vector embeddings run 100% locally — **no data sent to external APIs except Gemini**

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙌 Acknowledgements

- [pgvector](https://github.com/pgvector/pgvector) — Vector similarity search for PostgreSQL
- [sentence-transformers](https://www.sbert.net/) — Local embedding models
- [LangChain](https://langchain.com/) — LLM abstraction framework
- [LangGraph](https://langchain-ai.github.io/langgraph/) — Agent workflow orchestration
- [Google Gemini](https://ai.google.dev/) — LLM for reasoning and generation

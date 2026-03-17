# KnowledgeDock — Production-Style RAG App on Endee

An end-to-end, real-world **Retrieval‑Augmented Generation (RAG) AI Assistant** that turns messy PDFs/text into a searchable, citeable, personalized knowledge base.

This repo is designed like a startup product: multi-document ingestion, semantic search, filtered retrieval per user, chat memory, lightweight personalization signals, and a clean service boundary around **Endee** (the vector database).

---

## Step 1 — Problem Definition

### What problem are we solving?
Teams accumulate knowledge in:
- internal PDFs (runbooks, onboarding, postmortems)
- docs exports
- incident logs
- README fragments

But when someone asks *“What do I do when service X throws error Y?”* keyword search fails: wording changes, acronyms vary, and key context is spread across multiple files.

### Target users
- **Engineering teams**: devs, SREs, support engineers
- **Startup teams**: founders building fast without formal docs
- **Students/interns**: onboarding into unfamiliar stacks

### Pain points
- Searching PDFs/logs by keyword is unreliable
- Answers need **citations** (trust + auditability)
- Knowledge is multi-document and constantly changing
- People ask follow-up questions; the assistant needs **memory**

### Why AI + Vector DB?
- Embeddings enable **semantic similarity** (meaning > keywords)
- RAG enables **grounded answers** that quote your own data
- A vector DB enables low-latency retrieval over thousands/millions of chunks and supports filtering per user/tenant

---

## Step 2 — Solution Design (Architecture)

Text-based diagram:

```
User (Streamlit UI)
   ├─ Upload PDF/TXT
   └─ Ask a question
         |
FastAPI Backend
   ├─ Ingestion: parse → chunk → embed
   ├─ Endee Client: create index → insert vectors (with metadata + filters)
   ├─ Retrieval: embed query → Endee similarity search (filtered)
   ├─ Agentic RAG: rewrite → retrieve → personalize → answer with citations
   └─ Memory: store chat history + interactions (SQLite)
         |
Endee Vector DB (HTTP API, port 8080)
   ├─ HNSW ANN search
   ├─ Payload filtering
   └─ Vector + meta storage
```

### Components (in simple terms)
- **Embeddings**: converts text into a numeric vector that preserves meaning.
- **Endee (Vector DB)**: stores vectors and retrieves the closest vectors to a query (fast ANN) + metadata filtering.
- **Retriever**: queries Endee to get the most relevant chunks.
- **LLM/Logic**: uses retrieved chunks as “grounding” to answer reliably.
- **Memory + personalization**: stores chat history and user feedback to subtly rerank future results.

### Why Endee over a traditional DB?
Traditional DB indexes are built for exact matches; semantic retrieval requires **nearest-neighbor search** in high-dimensional space plus filtering. Endee is built for that workload (vector search + filtering + operational features).

---

## Step 3 — Core Features

- **Semantic search** (meaning-based, not keyword)
- **RAG chat**: grounded answers with **citations**
- **Multi-document support**: each upload becomes many searchable chunks
- **Per-user isolation**: filtering ensures users only search their own ingested content
- **Agentic workflow**:
  - query rewriting → retrieval → reranking (personalization) → answer synthesis
- **Memory**: recent chat context is used to keep conversations consistent
- **Personalization signal**: clicks/upvotes/downvotes adjust ranking lightly

---

## Step 4 — Technical Implementation

### Tech stack
- **Backend**: FastAPI
- **Frontend**: Streamlit
- **Embeddings**: `sentence-transformers`
- **Vector DB**: **Endee OSS** via its HTTP API
- **LLM**:
  - `ollama` (local open-source models), or
  - OpenAI (optional)
- **App state**: SQLite (documents, chunks, chat, interactions)

### How Endee is used
- **Create index**: `POST /api/v1/index/create`
- **Insert vectors**: `POST /api/v1/index/{index}/vector/insert`
- **Similarity search**: `POST /api/v1/index/{index}/search` (MessagePack results)
- **Filter**: query-time `filter` restricts results to `user_id`

---

## Step 5 — User Experience

Streamlit UI supports:
- Upload PDF/TXT
- Semantic search with result previews + feedback buttons
- Chat that returns an answer + sources

---

## Step 6 — Project Structure

```
.
├─ api/
│  ├─ main.py            # FastAPI endpoints
│  ├─ rag_agent.py       # agentic RAG workflow
│  ├─ llm.py             # OpenAI/Ollama adapter
│  ├─ db.py              # SQLite persistence (memory + personalization)
│  └─ config.py          # env config
├─ ingestion/
│  ├─ loaders.py         # PDF/TXT loading
│  └─ chunker.py         # chunking strategy
├─ embeddings/
│  └─ embedder.py        # sentence-transformers wrapper
├─ vector_db/
│  └─ endee_client.py    # Endee HTTP client (msgpack search decoding)
├─ frontend/
│  └─ app.py             # Streamlit UI
├─ endee/                # Endee OSS server source (already present)
├─ data/                 # app.db, uploads/, etc.
├─ requirements.txt
└─ .env.example
```

---

## Step 7 — Real-World Demonstration (Scenarios)

### Scenario 1: Onboarding a new engineer
Upload onboarding PDFs + runbooks. Ask:
- “How do I create an index and insert vectors in Endee?”
- “What’s the auth token header called and when is it required?”

### Scenario 2: Incident response
Upload incident logs + postmortems. Ask:
- “What steps fixed the 5xx spike last time?”
- “Which config flag controls the search batching behavior?”

### Scenario 3: Internal docs copilot (multi-doc)
Upload multiple PDF exports (specs, ADRs). Ask:
- “What are the constraints on k and dimension?”
- “How does filtering work in Endee’s search path?”

---

## Step 8 — Setup (Run Locally)

### Prereqs
- Python 3.10+
- Endee server running at `http://localhost:8080`
  - follow `endee/docs/getting-started.md`

### 1) Install Python deps

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Configure environment

Copy `.env.example` to `.env` and edit if needed.

### 3) Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

Health check:
- `GET http://localhost:8000/health`

### 4) Run the UI

```bash
set API_URL=http://localhost:8000
streamlit run frontend/app.py
```

---

## Step 9 — Bonus: Scaling to Production

To scale this into a real SaaS:
- **Multi-tenant indexes**: one index per tenant or shared index with strict filters
- **Async ingestion pipeline**: background workers + job status + retries
- **Better reranking**: cross-encoder reranker, MMR diversity, freshness boosts
- **Observability**: tracing retrieval latencies and token spend
- **Auth**: JWT + role-based access, per-tenant Endee auth tokens
- **Storage**: object store for raw docs, versioning, re-embedding jobs
- **Deployment**: Docker compose (Endee + API + UI), then Kubernetes

---

## Notes

- This project is intentionally built as a **real product slice**, not a toy notebook.
- Endee search responses are MessagePack; the client decodes them in `vector_db/endee_client.py`.


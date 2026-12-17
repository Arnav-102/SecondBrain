# Second Brain — Document RAG & 3D Knowledge Graph

[![Launch 24/7 Live Web App](https://img.shields.io/badge/Launch_Live_Demo-arnav--102.github.io%2FSecondBrain-8a2be2?style=for-the-badge)](https://arnav-102.github.io/SecondBrain/)

A full-stack **Retrieval-Augmented Generation (RAG)** web assistant with an interactive **Three.js 3D document graph**. It chunks `.pdf`, `.md`, and `.txt` files at word boundaries, indexes 384-dimensional dense embeddings (`all-MiniLM-L6-v2`) in **ChromaDB** using HNSW cosine distance, and optionally grounds **Groq LLM** responses with clickable source-chunk citations.

---

## Architecture & Operating Modes

1. **Local Full-Stack Mode (`FastAPI + ChromaDB + Groq`):**
   - **Ingestion (`POST /upload`):** Sanitizes filenames, enforces a `10 MiB` file cap, parses PDFs with `pypdf`, splits text with validated word-boundary chunking (`chunk_size=1000`, `overlap=200`), and indexes vectors into a cosine-configured ChromaDB collection (`hnsw:space=cosine`).
   - **Retrieval & Synthesis (`POST /chat`):** Queries ChromaDB for top-4 matching chunks, returns true cosine similarity (`1 - distance`) and retrieval latency (`time.perf_counter()`), and passes retrieved chunks to Groq (`llama-3.3-70b-versatile` primary + model fallbacks) when `GROQ_API_KEY` is configured in `backend/.env`. Returns retrieved passages directly when no API key is set.
   - **Security Posture:** Binds strictly to `127.0.0.1` by default, restricts CORS to an explicit origin allowlist (`ALLOWED_ORIGINS`), and never exposes backend `.env` credentials over HTTP.
2. **Standalone GitHub Pages Fallback (`Browser PDF.js + TF-IDF`):**
   - When opened without a local FastAPI backend (`https://arnav-102.github.io/SecondBrain/`), uploaded `.pdf`, `.md`, and `.txt` files are parsed directly in-browser via Mozilla **PDF.js** and ranked via **TF-IDF cosine similarity** (zero external server required; optional user-supplied Groq key stays strictly in the browser).
3. **Interactive 3D Knowledge Graph (`React 19 + TypeScript + Three.js`):**
   - Renders document hubs, chunk nodes, and animated connection pulses with clickable source-to-node highlighting, plus a toggleable `5,000-Node InstancedMesh Benchmark` to inspect single-draw-call GPU instancing framerate.

---

## Offline Retrieval Benchmark (`backend/eval_rag.py`)

Measured reproducibly on CPU (`Windows`, Python `3.13`, `chromadb 1.5.9`, `all-MiniLM-L6-v2` 384-dim ONNX) across a **1,000-chunk** synthetic multi-topic corpus (`20` labeled engineering topics, `20` evaluation queries after 1 warmup query):

| Metric | Measured Result |
|---|---|
| Corpus Size | `1,000` chunks (`hnsw:space = cosine`) |
| Index Build Time | `73.14 s` |
| Recall@1 | `1.000` (`20/20`) |
| Recall@3 | `1.000` (`20/20`) |
| MRR@3 | `1.000` |
| p50 Query Latency (embed + HNSW lookup) | `322.24 ms` |
| p95 Query Latency (embed + HNSW lookup) | `348.96 ms` |

Reproduce locally:
```bash
cd backend
python eval_rag.py
```

---

## Local Setup & Running Tests

```bash
# 1. Backend
cd backend
python -m venv venv
# Windows: .\venv\Scripts\activate  |  macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # optional: add GROQ_API_KEY
pytest tests -v
uvicorn main:app --host 127.0.0.1 --port 8000 --reload

# 2. Frontend
cd frontend
npm install
npm run dev
npm run build
```

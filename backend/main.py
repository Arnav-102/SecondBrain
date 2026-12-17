import hashlib
import math
import os
import tempfile
import time
import uuid

# Force all model/embedding/temp caches onto D: drive on Windows when available
if os.name == "nt" and os.path.exists("D:\\"):
    _cache_root = "D:\\second-brain-web-cache"
    os.makedirs(f"{_cache_root}\\temp", exist_ok=True)
    os.makedirs(f"{_cache_root}\\huggingface", exist_ok=True)
    os.makedirs(f"{_cache_root}\\chroma", exist_ok=True)
    os.makedirs(f"{_cache_root}\\userprofile\\.cache", exist_ok=True)
    os.environ.setdefault("TEMP", f"{_cache_root}\\temp")
    os.environ.setdefault("TMP", f"{_cache_root}\\temp")
    os.environ.setdefault("HF_HOME", f"{_cache_root}\\huggingface")
    os.environ.setdefault("CHROMA_CACHE_DIR", f"{_cache_root}\\chroma")
    os.environ.setdefault("USERPROFILE", f"{_cache_root}\\userprofile")
    os.environ.setdefault("HOME", f"{_cache_root}\\userprofile")

import chromadb
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader
import uvicorn

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB limit per uploaded file
ALLOWED_EXTENSIONS = (".pdf", ".txt", ".md")
DEFAULT_COLLECTION_NAME = "second_brain_docs_cosine"
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def load_env_once() -> None:
    """Load backend/.env variables once at startup without overwriting OS env."""
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                val = v.strip().strip('"').strip("'")
                if val:
                    os.environ.setdefault(k.strip(), val)


load_env_once()

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "https://arnav-102.github.io",
]
_raw_origins = os.environ.get("ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip()] or DEFAULT_ALLOWED_ORIGINS

app = FastAPI(title="Second Brain RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)

_chroma_db_path = os.environ.get(
    "CHROMA_DB_PATH",
    os.path.join(os.path.dirname(__file__), "chroma_db"),
)
chroma_client = chromadb.PersistentClient(path=_chroma_db_path)


def create_cosine_collection(
    client,
    name: str = DEFAULT_COLLECTION_NAME,
    embedding_function=None,
):
    """Return a ChromaDB collection configured with HNSW cosine distance."""
    kwargs = {"name": name, "metadata": {"hnsw:space": "cosine"}}
    if embedding_function is not None:
        kwargs["embedding_function"] = embedding_function
    return client.get_or_create_collection(**kwargs)


collection = create_cosine_collection(chroma_client)


def warmup_embeddings() -> None:
    """Pre-warm the ONNX embedding model in RAM when documents already exist."""
    try:
        if collection.count() > 0:
            collection.query(query_texts=["warmup"], n_results=1)
    except Exception:
        pass


warmup_embeddings()


def get_groq_client() -> Groq | None:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    return Groq(api_key=api_key)


class ChatRequest(BaseModel):
    message: str


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text content from all pages of a PDF file using pypdf."""
    reader = PdfReader(file_path)
    parts: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            parts.append(page_text)
    return "\n".join(parts)


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Split text into overlapping word-boundary-aware chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)
    min_split = max(1, int(chunk_size * 0.7))

    while start < total_len:
        end = min(total_len, start + chunk_size)
        if end < total_len:
            space_idx = cleaned.rfind(" ", start + min_split, end)
            if space_idx > start:
                end = space_idx

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break
        start = max(start + 1, end - overlap)

    return chunks


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "Second Brain RAG API is running.",
        "documents_indexed": collection.count(),
        "distance_metric": "cosine",
    }


@app.get("/documents")
def list_documents(
    limit: int = Query(default=200, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
):
    """Return distinct indexed documents and chunk counts with pagination."""
    try:
        total_chunks = collection.count()
        data = collection.get(
            include=["metadatas", "documents"],
            limit=limit,
            offset=offset,
        )
        metadatas = data.get("metadatas") or []
        documents = data.get("documents") or []
        doc_map: dict[str, dict] = {}
        for meta, doc_text in zip(metadatas, documents):
            if not meta:
                continue
            src = meta.get("source", "Unknown")
            if src not in doc_map:
                doc_map[src] = {"name": src, "chunks": 0, "chars": 0}
            doc_map[src]["chunks"] += 1
            doc_map[src]["chars"] += len(doc_text or "")

        result = []
        for src, info in doc_map.items():
            kb = max(0.1, round(info["chars"] / 1024, 1))
            result.append({
                "name": src,
                "chunks": info["chunks"],
                "size": f"{kb} KB ({info['chunks']} chunks)",
            })
        return {
            "documents": result,
            "total_chunks": total_chunks,
            "limit": limit,
            "offset": offset,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    safe_name = os.path.basename((file.filename or "").strip())
    if not safe_name or safe_name in (".", "..") or not safe_name.lower().endswith(ALLOWED_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail="Only valid PDF, TXT, and Markdown (.md) filenames are supported.",
        )

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    ext = os.path.splitext(safe_name)[1].lower()
    tmp_dir = tempfile.gettempdir()
    temp_path = os.path.join(tmp_dir, f"sb_{uuid.uuid4().hex[:8]}{ext}")
    try:
        with open(temp_path, "wb") as buffer:
            buffer.write(raw_bytes)

        if ext == ".pdf":
            text = extract_text_from_pdf(temp_path)
        else:
            with open(temp_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

        chunks = chunk_text(text)
        if not chunks:
            return {"status": "error", "message": "No readable text found in document."}

        try:
            collection.delete(where={"source": safe_name})
        except Exception:
            pass

        ids = [f"{safe_name}_{i}_{uuid.uuid4().hex[:8]}" for i in range(len(chunks))]
        metadatas = [{"source": safe_name, "chunk_index": i} for i in range(len(chunks))]

        t0 = time.perf_counter()
        collection.add(documents=chunks, metadatas=metadatas, ids=ids)
        embed_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "status": "success",
            "filename": safe_name,
            "chunks_processed": len(chunks),
            "embed_latency_ms": embed_ms,
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    safe_name = os.path.basename(filename.strip())
    if not safe_name or safe_name in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    try:
        collection.delete(where={"source": safe_name})
        return {"status": "success", "message": f"Deleted {safe_name} from knowledge base"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph")
def get_knowledge_graph(
    limit: int = Query(default=250, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
):
    """Return paginated 3D layout coordinates and links for indexed chunks."""
    try:
        total_chunks = collection.count()
        data = collection.get(
            include=["metadatas", "documents"],
            limit=limit,
            offset=offset,
        )
        ids = data.get("ids") or []
        metadatas = data.get("metadatas") or []
        documents = data.get("documents") or []

        nodes = []
        links = []
        doc_hubs: dict[str, str] = {}
        hub_coords: dict[str, tuple[float, float, float]] = {}

        sources = sorted(list({m.get("source", "Unknown") for m in metadatas if m}))
        num_sources = max(1, len(sources))

        for s_idx, src in enumerate(sources):
            angle = (2 * math.pi * s_idx) / num_sources
            radius = 18.0 if num_sources > 1 else 0.0
            hx = round(radius * math.cos(angle), 2)
            hz = round(radius * math.sin(angle), 2)
            hy = round(((s_idx % 3) - 1) * 6.0 if num_sources > 1 else 0.0, 2)
            hub_id = f"doc::{src}"
            doc_hubs[src] = hub_id
            hub_coords[src] = (hx, hy, hz)
            nodes.append({
                "id": hub_id,
                "label": src,
                "type": "document",
                "source": src,
                "preview": f"Source Document: {src}",
                "x": hx,
                "y": hy,
                "z": hz,
            })

        if len(sources) > 1:
            for i in range(len(sources)):
                links.append({
                    "source": doc_hubs[sources[i]],
                    "target": doc_hubs[sources[(i + 1) % len(sources)]],
                    "strength": 0.4,
                })

        for idx, (cid, meta, doc_text) in enumerate(zip(ids, metadatas, documents)):
            if not meta:
                continue
            src = meta.get("source", "Unknown")
            c_idx = meta.get("chunk_index", idx)
            hub_id = doc_hubs.get(src)
            px, py, pz = hub_coords.get(src, (0.0, 0.0, 0.0))

            # Deterministic local offset around parent document hub
            h = int(hashlib.md5(cid.encode("utf-8")).hexdigest()[:8], 16)
            theta = (h % 360) * (math.pi / 180.0)
            phi = ((h >> 8) % 180) * (math.pi / 180.0)
            r = 4.0 + ((h >> 16) % 70) / 10.0

            cx = round(px + r * math.sin(phi) * math.cos(theta), 2)
            cy = round(py + r * math.cos(phi), 2)
            cz = round(pz + r * math.sin(phi) * math.sin(theta), 2)

            cleaned = (doc_text or "").strip().replace("\n", " ")
            nodes.append({
                "id": cid,
                "label": f"{src} #{c_idx + 1}",
                "type": "chunk",
                "source": src,
                "chunk_index": c_idx,
                "preview": cleaned[:240],
                "fullText": cleaned,
                "x": cx,
                "y": cy,
                "z": cz,
            })

            if hub_id:
                links.append({
                    "source": hub_id,
                    "target": cid,
                    "strength": 0.8,
                })

        return {
            "nodes": nodes,
            "links": links,
            "total_chunks": total_chunks,
            "limit": limit,
            "offset": offset,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
def chat_with_brain(request: ChatRequest):
    query = request.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    t_start = time.perf_counter()
    total_docs = collection.count()
    sources_out = []
    context_parts = []

    if total_docs > 0:
        n_res = min(4, total_docs)
        results = collection.query(
            query_texts=[query],
            n_results=n_res,
            include=["documents", "metadatas", "distances"],
        )
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        for doc_text, meta, dist in zip(docs, metas, dists):
            src_name = (meta or {}).get("source", "Document")
            c_idx = (meta or {}).get("chunk_index", 0)
            cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            similarity = round(cosine_sim * 100, 1)
            context_parts.append(f"[Source: {src_name}, Chunk #{c_idx + 1}]\n{doc_text}")
            sources_out.append({
                "source": src_name,
                "chunk_index": c_idx,
                "similarity": similarity,
                "snippet": (doc_text or "").strip().replace("\n", " ")[:260],
            })

    retrieval_ms = round((time.perf_counter() - t_start) * 1000, 2)
    context = "\n\n".join(context_parts)

    groq_client = get_groq_client()
    if groq_client is None:
        if sources_out:
            bullets = "\n\n".join(
                f"- **Chunk #{s['chunk_index'] + 1}** (`{s['similarity']}%` cosine similarity from `{s['source']}`):\n  > {s['snippet']}..."
                for s in sources_out[:3]
            )
            return {
                "reply": (
                    f"**[Local ChromaDB Cosine Retrieval — `{retrieval_ms} ms`]**\n\n"
                    f"Top matching passages retrieved from your knowledge base "
                    f"*(set `GROQ_API_KEY` in `backend/.env` to enable Groq LLM synthesis)*:\n\n"
                    f"{bullets}"
                ),
                "retrieval_latency_ms": retrieval_ms,
                "sources": sources_out,
            }
        return {
            "reply": "No documents uploaded yet, and `GROQ_API_KEY` is not set. Upload a PDF, Markdown, or TXT file to query ChromaDB.",
            "retrieval_latency_ms": retrieval_ms,
            "sources": [],
        }

    system_prompt = (
        "You are 'Second Brain', a retrieval-augmented knowledge assistant. "
        "Use the retrieved context chunks below to answer the user's question accurately and concisely. "
        "Cite the source document name and chunk number when referencing facts from the context. "
        "If the context does not contain the answer, state clearly what is and isn't in the uploaded knowledge base.\n\n"
        f"Retrieved Context:\n{context if context else 'No documents uploaded yet.'}"
    )

    last_err = None
    for model_id in GROQ_MODELS:
        try:
            completion = groq_client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                temperature=0.3,
                max_tokens=1024,
            )
            reply = completion.choices[0].message.content
            return {
                "reply": reply,
                "retrieval_latency_ms": retrieval_ms,
                "model": model_id,
                "sources": sources_out,
            }
        except Exception as e:
            last_err = str(e)
            continue

    return {
        "reply": f"Error calling Groq API: {last_err}",
        "retrieval_latency_ms": retrieval_ms,
        "sources": sources_out,
    }


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=True)

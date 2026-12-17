import hashlib
import math
import os
import sys
import tempfile

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# Force isolated temp Chroma path before importing main
os.environ.setdefault("CHROMA_DB_PATH", os.path.join(tempfile.gettempdir(), "sb_pytest_chroma"))

import main  # noqa: E402


class DeterministicTestEF(EmbeddingFunction[Documents]):
    """Offline deterministic bag-of-words embedding function for fast CI API tests."""

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        vecs: list[list[float]] = []
        for doc in input:
            v = [0.0] * 32
            for tok in doc.lower().split():
                idx = int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:4], "little") % 32
                v[idx] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            vecs.append([x / norm for x in v])
        return vecs

    @staticmethod
    def name() -> str:
        return "deterministic_test_ef"


@pytest.fixture()
def client(monkeypatch):
    """Provide a TestClient backed by an isolated in-memory ChromaDB cosine collection."""
    ephemeral = chromadb.EphemeralClient()
    col_name = "test_cosine_collection"
    try:
        ephemeral.delete_collection(col_name)
    except Exception:
        pass
    test_col = main.create_cosine_collection(
        ephemeral,
        name=col_name,
        embedding_function=DeterministicTestEF(),
    )
    monkeypatch.setattr(main, "collection", test_col)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with TestClient(main.app) as c:
        yield c


def test_chunk_text_word_boundaries_and_validation():
    assert main.chunk_text("   \n\t  ") == []

    text = " ".join(f"word{i}" for i in range(120))
    chunks = main.chunk_text(text, chunk_size=120, overlap=30)
    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)
    # Ensure last chunk does not duplicate tail beyond length
    assert "word119" in chunks[-1]

    with pytest.raises(ValueError):
        main.chunk_text("hello world", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        main.chunk_text("hello world", chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        main.chunk_text("hello world", chunk_size=100, overlap=-5)


def test_health_and_documents_pagination(client):
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["distance_metric"] == "cosine"
    assert body["documents_indexed"] == 0

    for idx in range(3):
        up = client.post(
            "/upload",
            files={"file": (f"note_{idx}.txt", f"Document {idx} discusses FastAPI pagination.", "text/plain")},
        )
        assert up.status_code == 200

    p1 = client.get("/documents?limit=1&offset=0").json()
    p2 = client.get("/documents?limit=2&offset=1").json()
    assert p1["total_chunks"] == 3
    assert len(p1["documents"]) == 1
    assert len(p2["documents"]) == 2


def test_upload_sanitizes_filename_rejects_bad_ext_and_oversized(client):
    bad_ext = client.post(
        "/upload",
        files={"file": ("malware.exe", b"binary", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    too_big = b"a" * (main.MAX_UPLOAD_BYTES + 1)
    big_res = client.post(
        "/upload",
        files={"file": ("huge.txt", too_big, "text/plain")},
    )
    assert big_res.status_code == 413

    traversal = client.post(
        "/upload",
        files={"file": ("../../nested/notes.md", b"ChromaDB cosine search notes for testing.", "text/markdown")},
    )
    assert traversal.status_code == 200
    payload = traversal.json()
    assert payload["filename"] == "notes.md"
    assert payload["chunks_processed"] == 1

    graph = client.get("/graph").json()
    assert any(n["source"] == "notes.md" for n in graph["nodes"])

    del_res = client.delete("/documents/notes.md")
    assert del_res.status_code == 200
    assert client.get("/").json()["documents_indexed"] == 0


def test_sync_key_removed_and_cors_restricted(client):
    res = client.get("/sync-key")
    assert res.status_code == 404

    untrusted = client.options(
        "/chat",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert untrusted.headers.get("access-control-allow-origin") is None

    trusted = client.get("/", headers={"Origin": "https://arnav-102.github.io"})
    assert trusted.headers.get("access-control-allow-origin") == "https://arnav-102.github.io"
    assert "access-control-allow-private-network" not in trusted.headers


def test_chat_empty_rejected_and_offline_retrieval_returns_cosine_sources(client):
    empty = client.post("/chat", json={"message": "   "})
    assert empty.status_code == 400

    client.post(
        "/upload",
        files={
            "file": (
                "guide.md",
                b"PostgreSQL uses B-tree indexes and MVCC isolation for reliable transactional queries.",
                "text/markdown",
            )
        },
    )

    chat = client.post("/chat", json={"message": "How does PostgreSQL handle indexing and transactions?"})
    assert chat.status_code == 200
    data = chat.json()
    assert isinstance(data["retrieval_latency_ms"], float)
    assert data["retrieval_latency_ms"] >= 0.0
    assert len(data["sources"]) == 1
    assert data["sources"][0]["source"] == "guide.md"
    assert 0.0 <= data["sources"][0]["similarity"] <= 100.0
    assert "Local ChromaDB Cosine Retrieval" in data["reply"]

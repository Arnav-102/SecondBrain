"""Reproducible offline ChromaDB HNSW cosine retrieval benchmark.

Indexes 1,000 realistic synthetic technical chunks across 20 labeled engineering
topics into a temporary ChromaDB collection configured with cosine distance,
then measures Recall@1, Recall@3, MRR@3, and real query latency (p50/p95/max).
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import tempfile
import time

import chromadb

TOPICS = [
    ("postgres_indexing", "PostgreSQL B-tree, GIN, and BRIN index internals", "B-tree composite indexes accelerate WHERE filters and ORDER BY clauses while MVCC tracks tuple visibility in PostgreSQL."),
    ("fastapi_async", "FastAPI ASGI concurrency and Pydantic validation", "FastAPI validates incoming JSON payloads via Pydantic v2 models and runs async endpoints on uvicorn workers."),
    ("docker_multistage", "Docker multi-stage builds and container layer caching", "Multi-stage Dockerfiles separate build toolchains from slim runtime images to minimize image attack surface and size."),
    ("onnx_webassembly", "Client-side ONNX Runtime WebAssembly inference", "ONNX Runtime Web executes exported PyTorch models in browser WebAssembly threads with zero server round-trips."),
    ("react_reconciliation", "React fiber reconciliation and memoization patterns", "React batches state transitions and avoids redundant DOM mutations via key stability and useMemo hooks."),
    ("threejs_instancing", "Three.js InstancedMesh GPU draw-call batching", "THREE.InstancedMesh renders thousands of repeated geometries inside a single WebGL draw call using transform matrices."),
    ("chromadb_hnsw", "ChromaDB HNSW approximate nearest neighbor search", "HNSW hierarchical navigable small world graphs trade controlled recall-latency budgets via cosine distance lookups."),
    ("pytest_fixtures", "Pytest dependency injection and ephemeral test fixtures", "Pytest fixtures isolate stateful external clients with monkeypatch and temporary directories for deterministic CI runs."),
    ("kafka_partitions", "Apache Kafka partition ordering and consumer offsets", "Kafka preserves strict message ordering per partition key while consumer groups checkpoint committed offsets reliably."),
    ("github_actions_ci", "GitHub Actions workflow matrix and automated gating", "Automated CI workflows execute unit tests, static type checks, and production builds on every pull request."),
    ("oauth_pkce", "OAuth 2.0 Authorization Code flow with PKCE", "Public single-page clients must use Authorization Code flow with PKCE instead of exposing static secrets cross-origin."),
    ("cors_pna", "Browser Same-Origin Policy, CORS, and Private Network Access", "Wildcard CORS headers paired with private network opt-ins allow arbitrary websites to read loopback API responses."),
    ("redis_caching", "Redis TTL caching and cache stampede prevention", "Read-through Redis caches store serialized JSON entries with jittered TTL expiration to prevent thundering herds."),
    ("sql_window_fns", "SQL ROW_NUMBER, RANK, and LAG window analytics", "Analytic window functions partition result sets and compute rolling ranks or deltas without collapsing rows."),
    ("pytorch_transfer", "PyTorch ResNet18 transfer learning and StepLR", "Transfer learning fine-tunes pre-trained convolutional backbones using separate train, validation, and held-out test splits."),
    ("pdfjs_extraction", "Browser PDF.js text layer extraction and chunking", "Mozilla PDF.js decodes compressed PDF content streams page-by-page directly inside Web Workers in browsers."),
    ("linux_systemd", "Linux process supervision, cgroups, and journald logs", "Systemd service units constrain memory via cgroups, restart crashed daemons cleanly, and stream structured logs."),
    ("rest_pagination", "Cursor and offset pagination in RESTful APIs", "Paginated list endpoints bound payload size and memory pressure using limit and offset or keyset cursors."),
    ("prometheus_histograms", "Prometheus latency histograms and Grafana quantiles", "Histogram buckets export cumulative request durations so PromQL histogram_quantile computes p95 service latency."),
    ("rag_evaluation", "Offline RAG evaluation with Recall@K and MRR", "Information retrieval benchmarks track Recall@K and Mean Reciprocal Rank over labeled query-to-document ground truth."),
]

QUERIES = [
    ("How do composite B-tree indexes work with MVCC in PostgreSQL?", "postgres_indexing"),
    ("How does FastAPI validate JSON requests with Pydantic?", "fastapi_async"),
    ("Why use Docker multi-stage builds for smaller containers?", "docker_multistage"),
    ("How does ONNX Runtime run PyTorch models in browser WebAssembly?", "onnx_webassembly"),
    ("How does React avoid unnecessary DOM updates with memoization?", "react_reconciliation"),
    ("How does THREE.InstancedMesh reduce WebGL draw calls?", "threejs_instancing"),
    ("How does ChromaDB HNSW search use cosine distance?", "chromadb_hnsw"),
    ("How do pytest fixtures isolate tests with temporary directories?", "pytest_fixtures"),
    ("How do Kafka consumer groups track partition offsets?", "kafka_partitions"),
    ("What checks run in GitHub Actions CI on pull requests?", "github_actions_ci"),
    ("Why should browser SPAs use OAuth Authorization Code with PKCE?", "oauth_pkce"),
    ("How does wildcard CORS risk private localhost endpoint leaks?", "cors_pna"),
    ("How do you prevent Redis cache stampedes with jittered TTL?", "redis_caching"),
    ("When do you use SQL ROW_NUMBER and LAG window functions?", "sql_window_fns"),
    ("Why keep a separate held-out test split in PyTorch ResNet18 training?", "pytorch_transfer"),
    ("How does PDF.js extract text from PDF streams in browsers?", "pdfjs_extraction"),
    ("How do systemd units manage restarts and cgroups on Linux?", "linux_systemd"),
    ("Why paginate REST list endpoints with limit and offset?", "rest_pagination"),
    ("How does Prometheus compute p95 latency quantiles?", "prometheus_histograms"),
    ("What metrics evaluate offline RAG retrieval quality?", "rag_evaluation"),
]


def build_corpus(total_chunks: int = 1000) -> tuple[list[str], list[dict], list[str]]:
    docs, metas, ids = [], [], []
    for i in range(total_chunks):
        topic_id, title, fact = TOPICS[i % len(TOPICS)]
        variant = i // len(TOPICS)
        text = (
            f"[{title} — Section {variant + 1}] {fact} "
            f"Reference note #{i:04d} covering topic {topic_id} architecture, trade-offs, and failure modes."
        )
        docs.append(text)
        metas.append({"topic": topic_id, "variant": variant})
        ids.append(f"chunk_{i:04d}")
    return docs, metas, ids


def main() -> None:
    tmp_root = os.environ.get("TEMP", tempfile.gettempdir())
    bench_dir = os.path.join(tmp_root, "secondbrain_eval_chroma")
    if os.path.exists(bench_dir):
        shutil.rmtree(bench_dir, ignore_errors=True)
    os.makedirs(bench_dir, exist_ok=True)

    try:
        client = chromadb.PersistentClient(path=bench_dir)
        col = client.get_or_create_collection(
            name="eval_cosine_1000",
            metadata={"hnsw:space": "cosine"},
        )

        docs, metas, ids = build_corpus(1000)
        t_idx0 = time.perf_counter()
        batch_size = 200
        for start in range(0, len(docs), batch_size):
            end = start + batch_size
            col.add(documents=docs[start:end], metadatas=metas[start:end], ids=ids[start:end])
        index_sec = round(time.perf_counter() - t_idx0, 2)

        # Warm up embedding model once before timing queries
        col.query(query_texts=["warmup query"], n_results=3)

        latencies_ms: list[float] = []
        hits_at_1 = 0
        hits_at_3 = 0
        rr_sum = 0.0

        for query, expected_topic in QUERIES:
            t0 = time.perf_counter()
            res = col.query(query_texts=[query], n_results=3, include=["metadatas"])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            retrieved_topics = [m["topic"] for m in (res.get("metadatas") or [[]])[0]]
            if retrieved_topics and retrieved_topics[0] == expected_topic:
                hits_at_1 += 1
            if expected_topic in retrieved_topics:
                hits_at_3 += 1
                rr_sum += 1.0 / (retrieved_topics.index(expected_topic) + 1)

        lat_sorted = sorted(latencies_ms)
        p50 = round(statistics.median(lat_sorted), 2)
        p95 = round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 2)
        max_ms = round(max(lat_sorted), 2)

        report = {
            "corpus_chunks": col.count(),
            "queries_evaluated": len(QUERIES),
            "distance_metric": "cosine",
            "embedding_model": "all-MiniLM-L6-v2 (384-dim ONNX)",
            "index_build_sec": index_sec,
            "recall_at_1": round(hits_at_1 / len(QUERIES), 3),
            "recall_at_3": round(hits_at_3 / len(QUERIES), 3),
            "mrr_at_3": round(rr_sum / len(QUERIES), 3),
            "p50_latency_ms": p50,
            "p95_latency_ms": p95,
            "max_latency_ms": max_ms,
        }
        out_path = os.path.join(tmp_root, "secondbrain_eval_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(json.dumps(report, indent=2))
    finally:
        shutil.rmtree(bench_dir, ignore_errors=True)


if __name__ == "__main__":
    main()

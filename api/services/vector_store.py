"""
Qdrant vector store wrapper.

Supports two modes (set QDRANT_MODE env var):
  - remote  (default): connects to Qdrant running in Docker / remote host
  - local            : uses qdrant-client with on-disk persistent storage
                       (no Docker needed; data survives restarts)

For local mode, set QDRANT_PATH to choose the storage directory.
Default local path: ./qdrant_data
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import ScoredPoint, QueryResponse

# Load .env explicitly so env vars are available at module init time
load_dotenv()

_client: QdrantClient | None = None


def _collection() -> str:
    return os.getenv("COLLECTION_NAME", "cbir_index")


def _mode() -> str:
    return os.getenv("QDRANT_MODE", "remote")


def _local_path() -> str:
    return os.getenv("QDRANT_PATH", "./qdrant_data")


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        if _mode() == "local":
            path = _local_path()
            print(f"[VectorStore] Using local persistent Qdrant at '{path}'")
            _client = QdrantClient(path=path)
        else:
            host = os.getenv("QDRANT_HOST", "localhost")
            port = int(os.getenv("QDRANT_PORT", 6333))
            _client = QdrantClient(host=host, port=port, timeout=30)
            print(f"[VectorStore] Connected to Qdrant at {host}:{port}")
    return _client


def search(
    query_vector: np.ndarray,
    top_k: int = 20,
    score_threshold: float = 0.0,
) -> List[ScoredPoint]:
    """
    Run ANN search and return up to *top_k* ScoredPoint results.
    Compatible with qdrant-client >= 1.7.
    """
    client = get_client()
    col = _collection()

    # qdrant-client >= 1.9 removed client.search() — use query_points instead
    try:
        response = client.query_points(
            collection_name=col,
            query=query_vector.tolist(),
            limit=top_k,
            score_threshold=score_threshold if score_threshold > 0 else None,
            with_payload=True,
        )
        # query_points returns a QueryResponse; .points is List[ScoredPoint]
        return response.points
    except AttributeError:
        # Fallback for older qdrant-client versions that still have .search()
        return client.search(
            collection_name=col,
            query_vector=query_vector.tolist(),
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
        )


def collection_stats() -> Dict[str, Any]:
    client = get_client()
    col = _collection()
    try:
        info = client.get_collection(col)
        return {
            "collection": col,
            "total_vectors": info.points_count,
            "status": str(info.status),
        }
    except Exception as e:
        return {"collection": col, "total_vectors": 0, "status": f"error: {e}"}

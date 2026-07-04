"""
/api/index  — collection statistics endpoint.
"""

from __future__ import annotations

import os
from fastapi import APIRouter
from api.schemas import IndexStats
from api.services import vector_store

router = APIRouter(prefix="/api/index", tags=["index"])


@router.get("/stats", response_model=IndexStats, summary="Index statistics")
async def index_stats():
    """Return information about the Qdrant collection (size, model, status)."""
    stats = vector_store.collection_stats()
    return IndexStats(
        collection=stats["collection"],
        total_vectors=stats.get("total_vectors") or 0,
        model=os.getenv("CLIP_MODEL", "ViT-L-14"),
        embed_dim=768,
        status=stats.get("status", "unknown"),
    )

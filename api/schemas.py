"""Pydantic schemas for API request/response models."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ImageMetadata(BaseModel):
    filename: str
    path: str
    width: int
    height: int
    format: str
    size_bytes: int
    thumbnail: Optional[str] = None


class SearchHit(BaseModel):
    id: str = Field(description="Unique image ID (SHA-1 hex)")
    score: float = Field(description="Cosine similarity [0, 1]")
    thumbnail_url: str = Field(description="URL to serve the thumbnail")
    image_url: str = Field(description="URL to serve the full image")
    metadata: ImageMetadata


class SearchResponse(BaseModel):
    query_id: str
    total_results: int
    results: List[SearchHit]


class IndexStats(BaseModel):
    collection: str
    total_vectors: int
    model: str
    embed_dim: int
    status: str

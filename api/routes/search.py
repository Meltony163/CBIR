"""
/api/search  — image-to-image retrieval endpoint.
"""

from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from api.schemas import ImageMetadata, SearchHit, SearchResponse
from api.services import embedder, vector_store, reranker

router = APIRouter(prefix="/api/search", tags=["search"])

TOP_K: int = int(os.getenv("TOP_K", 20))
RERANK_CANDIDATES: int = int(os.getenv("RERANK_CANDIDATES", 50))
THUMBS_DIR: str = os.getenv("THUMBNAILS_DIR", "./data/thumbnails")
IMAGES_DIR: str = os.getenv("IMAGES_DIR", "./data/images")


def _hit_to_schema(hit, base_url: str = "") -> SearchHit:
    payload = hit.payload or {}
    thumb = payload.get("thumbnail")
    img_id = payload.get("img_id", str(hit.id))
    filename = payload.get("filename", "unknown")

    thumb_url = f"{base_url}/thumbnails/{thumb}" if thumb else ""
    image_url = f"{base_url}/images/{filename}"

    return SearchHit(
        id=img_id,
        score=round(float(hit.score), 4),
        thumbnail_url=thumb_url,
        image_url=image_url,
        metadata=ImageMetadata(
            filename=payload.get("filename", ""),
            path=payload.get("path", ""),
            width=payload.get("width", 0),
            height=payload.get("height", 0),
            format=payload.get("format", ""),
            size_bytes=payload.get("size_bytes", 0),
            thumbnail=thumb,
        ),
    )


@router.post("/by-image", response_model=SearchResponse, summary="Search by uploaded image")
async def search_by_image(
    file: UploadFile = File(..., description="Query image (jpg/png/webp)"),
    k: int = TOP_K,
):
    """
    Upload a query image and retrieve the K most visually similar images
    from the indexed corpus using CLIP ViT-L/14 embeddings + cosine ANN.
    """
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(400, f"Expected image/*, got {file.content_type}")

    raw = await file.read()
    try:
        query_image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Cannot decode image: {e}")

    q_w, q_h = query_image.size

    # Embed
    vec = embedder.embed_image(query_image)

    # ANN search (fetch more candidates for re-ranking)
    candidates = vector_store.search(vec, top_k=min(RERANK_CANDIDATES, max(k * 3, 50)))

    # Re-rank
    ranked = reranker.rerank(candidates, query_width=q_w, query_height=q_h)[:k]

    return SearchResponse(
        query_id=str(uuid.uuid4()),
        total_results=len(ranked),
        results=[_hit_to_schema(h) for h in ranked],
    )

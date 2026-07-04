"""
Singleton CLIP embedder used by the API.
Loaded once at startup via FastAPI lifespan.
"""

from __future__ import annotations

import os
import numpy as np
from PIL import Image

from ingestion.extractor import CLIPExtractor

_extractor: CLIPExtractor | None = None


def get_extractor() -> CLIPExtractor:
    global _extractor
    if _extractor is None:
        _extractor = CLIPExtractor(
            model_name=os.getenv("CLIP_MODEL", "ViT-L-14"),
            pretrained=os.getenv("CLIP_PRETRAINED", "openai"),
            device=os.getenv("DEVICE", None),
        )
    return _extractor


def embed_image(image: Image.Image) -> np.ndarray:
    """Return L2-normalised 768-d embedding for a single PIL image."""
    return get_extractor().embed_single(image)

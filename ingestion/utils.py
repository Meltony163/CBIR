"""Shared utilities for the ingestion pipeline."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from PIL import Image


def image_id(path: str | Path) -> str:
    """Stable unique ID for an image: SHA-1 of its absolute path."""
    return hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()


def make_thumbnail(src_path: str | Path, out_dir: str | Path, size: int = 256) -> str:
    """
    Create a square thumbnail for *src_path* under *out_dir*.
    Returns the thumbnail's absolute path string.
    """
    src = Path(src_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    thumb_name = image_id(src) + ".jpg"
    thumb_path = out_dir / thumb_name

    if not thumb_path.exists():
        img = Image.open(src).convert("RGB")
        img.thumbnail((size, size), Image.LANCZOS)
        img.save(thumb_path, "JPEG", quality=85)

    return str(thumb_path)


def get_image_metadata(path: str | Path) -> dict:
    """Return basic metadata dict for a given image path."""
    p = Path(path)
    try:
        with Image.open(p) as img:
            width, height = img.size
            fmt = img.format or "UNKNOWN"
    except Exception:
        width, height, fmt = 0, 0, "UNKNOWN"

    return {
        "filename": p.name,
        "path": str(p),
        "width": width,
        "height": height,
        "format": fmt,
        "size_bytes": p.stat().st_size if p.exists() else 0,
    }

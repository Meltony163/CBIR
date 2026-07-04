"""
CBIR Ingestion Pipeline
=======================
Batch-embeds all images in a directory and upserts vectors + metadata
into Qdrant.

Usage
-----
    python -m ingestion.ingest --source ./data/images --batch-size 64

Flags
-----
    --source        Path to image folder (default: ./data/images)
    --batch-size    Images per GPU batch (default: 64)
    --workers       DataLoader workers (default: 4)
    --checkpoint    File to track already-indexed IDs (default: .ckpt)
    --thumbs-dir    Where to write thumbnails (default: ./data/thumbnails)
    --qdrant-host   Qdrant host (default: localhost)
    --qdrant-port   Qdrant port (default: 6333)
    --collection    Qdrant collection name (default: cbir_index)
    --reset         Drop and recreate collection before ingesting
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from ingestion.extractor import CLIPExtractor
from ingestion.dataset import ImageFolderDataset
from ingestion.utils import image_id, make_thumbnail, get_image_metadata

load_dotenv()

EMBED_DIM = 768  # CLIP ViT-L/14


# ─── Qdrant helpers ──────────────────────────────────────────────────────────

def get_or_create_collection(client: QdrantClient, name: str, reset: bool) -> None:
    existing = {c.name for c in client.get_collections().collections}
    if name in existing:
        if reset:
            print(f"[Qdrant] Dropping existing collection '{name}' ...")
            client.delete_collection(name)
        else:
            print(f"[Qdrant] Collection '{name}' already exists — resuming.")
            return
    print(f"[Qdrant] Creating collection '{name}' (dim={EMBED_DIM}, Cosine) ...")
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
    )


def load_checkpoint(path: str) -> set[str]:
    if os.path.exists(path):
        with open(path) as f:
            return set(json.load(f))
    return set()


def save_checkpoint(path: str, indexed: set[str]) -> None:
    with open(path, "w") as f:
        json.dump(list(indexed), f)


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_ingestion(args: argparse.Namespace) -> None:
    # Connect to Qdrant (local disk or remote)
    qdrant_mode = os.getenv("QDRANT_MODE", "remote")
    qdrant_path = os.getenv("QDRANT_PATH", "./qdrant_data")

    if qdrant_mode == "local":
        print(f"[Qdrant] Using local persistent mode at '{qdrant_path}'")
        client = QdrantClient(path=qdrant_path)
    else:
        client = QdrantClient(host=args.qdrant_host, port=args.qdrant_port, timeout=60)
        print(f"[Qdrant] Connecting to {args.qdrant_host}:{args.qdrant_port}")

    get_or_create_collection(client, args.collection, args.reset)

    # Load checkpoint (already-indexed IDs)
    indexed_ids = load_checkpoint(args.checkpoint)
    print(f"[Checkpoint] {len(indexed_ids):,} images already indexed.")

    # Dataset
    dataset = ImageFolderDataset(args.source)
    paths = [str(p) for p in dataset.paths]

    # Filter out already-indexed
    pending = [p for p in paths if image_id(p) not in indexed_ids]
    print(f"[Ingest] {len(pending):,} images to process ({len(paths) - len(pending):,} skipped).")

    if not pending:
        print("[Ingest] Nothing to do.")
        return

    # Extractor
    extractor = CLIPExtractor(
        model_name=os.getenv("CLIP_MODEL", "ViT-L-14"),
        pretrained=os.getenv("CLIP_PRETRAINED", "openai"),
        device=os.getenv("DEVICE", None),
    )

    thumbs_dir = Path(args.thumbs_dir)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # Process in batches
    batch_size = args.batch_size
    upsert_buffer: list[PointStruct] = []
    UPSERT_EVERY = 256  # flush to Qdrant every N points

    with tqdm(total=len(pending), unit="img", desc="Ingesting") as pbar:
        for start in range(0, len(pending), batch_size):
            batch_paths = pending[start : start + batch_size]

            # Extract embeddings
            vectors = extractor.embed_images(batch_paths)  # (B, 768)

            for path, vec in zip(batch_paths, vectors):
                img_id = image_id(path)
                meta = get_image_metadata(path)

                # Create thumbnail
                try:
                    thumb = make_thumbnail(path, thumbs_dir)
                    meta["thumbnail"] = str(Path(thumb).name)
                except Exception:
                    meta["thumbnail"] = None

                upsert_buffer.append(
                    PointStruct(
                        id=int(img_id[:8], 16),   # 32-bit int from first 8 hex chars
                        vector=vec.tolist(),
                        payload={**meta, "img_id": img_id},
                    )
                )
                indexed_ids.add(img_id)

            # Flush buffer
            if len(upsert_buffer) >= UPSERT_EVERY or start + batch_size >= len(pending):
                client.upsert(collection_name=args.collection, points=upsert_buffer)
                upsert_buffer.clear()
                save_checkpoint(args.checkpoint, indexed_ids)

            pbar.update(len(batch_paths))

    total = client.get_collection(args.collection).points_count
    print(f"\n[Done] Collection '{args.collection}' now has {total:,} vectors.")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CBIR Ingestion Pipeline")
    p.add_argument("--source",      default="./data/images",      help="Image folder")
    p.add_argument("--batch-size",  type=int, default=64,          help="GPU batch size")
    p.add_argument("--workers",     type=int, default=4,           help="DataLoader workers")
    p.add_argument("--checkpoint",  default=".indexed.json",       help="Checkpoint file")
    p.add_argument("--thumbs-dir",  default="./data/thumbnails",   help="Thumbnail output dir")
    p.add_argument("--qdrant-host", default=os.getenv("QDRANT_HOST", "localhost"))
    p.add_argument("--qdrant-port", type=int, default=int(os.getenv("QDRANT_PORT", 6333)))
    p.add_argument("--collection",  default=os.getenv("COLLECTION_NAME", "cbir_index"))
    p.add_argument("--reset",       action="store_true",           help="Drop collection first")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    run_ingestion(args)

<div align="center">

# 🔍 CBIR Engine

### Content-Based Image Retrieval powered by CLIP & Qdrant

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC143C)](https://qdrant.tech/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docs.docker.com/compose/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Drop an image → get visually similar images in milliseconds.**

A production-grade visual search engine using **OpenAI CLIP ViT-L/14** embeddings stored in **Qdrant** vector database, served through a **FastAPI** backend and a sleek dark-mode web UI.

</div>

---

## ✨ Features

- 🧠 **CLIP ViT-L/14 (768-d, fp16)** — state-of-the-art vision-language embeddings
- ⚡ **Sub-100 ms query latency** — HNSW approximate nearest-neighbor search via Qdrant
- 🔄 **Cosine + Aspect-Ratio Re-ranking** — smarter result ordering beyond raw similarity
- 🖼️ **Drag-and-drop UI** — glassmorphism dark-mode SPA with lightbox gallery
- 🐳 **Full Docker Compose stack** — one command to start everything
- 💾 **Two Qdrant modes** — remote Docker or local on-disk (no Docker needed)
- ✅ **Resumable ingestion** — checkpoint system so interrupted runs continue from where they left off

---

## 🏗️ Architecture

```
┌─────────────────────┐     CLIP ViT-L/14      ┌─────────────────────┐
│  COCO val2017       │  ─── 768-d vectors ──►  │   Qdrant (Docker)   │
│  5 000 images       │                          │   HNSW / Cosine     │
└─────────────────────┘                          └──────────┬──────────┘
                                                            │  ANN Search
┌─────────────────────┐     FastAPI /search      ┌──────────▼──────────┐
│  Web UI (SPA)       │  ◄── ranked results ───  │  Re-ranker service  │
│  Drag-drop + Light- │                          │  Cosine + Aspect    │
│  box                │  ──── query image ────►  │  Ratio              │
└─────────────────────┘                          └─────────────────────┘
```

| Component | Technology |
|-----------|-----------|
| **Backbone** | OpenAI CLIP `ViT-L-14` — 768-d embeddings, fp16 |
| **Vector DB** | Qdrant with HNSW index, Cosine distance |
| **API** | FastAPI — async endpoints, Pydantic v2 schemas |
| **UI** | Vanilla JS SPA — dark glassmorphism, drag-and-drop, lightbox |

---

## 📁 Project Structure

```
cbir-engine/
├── api/
│   ├── main.py               # FastAPI app entry point
│   ├── schemas.py            # Pydantic request / response models
│   ├── routes/
│   │   ├── search.py         # POST /api/search/by-image
│   │   └── index.py          # GET  /api/index/stats
│   └── services/
│       ├── embedder.py       # Singleton CLIP model wrapper
│       ├── vector_store.py   # Qdrant client (remote + local modes)
│       └── reranker.py       # Cosine + aspect-ratio re-ranking
├── ingestion/
│   ├── extractor.py          # CLIP ViT-L/14 batch feature extractor
│   ├── dataset.py            # Image folder DataLoader
│   ├── ingest.py             # Batch ingestion pipeline + Qdrant upsert
│   └── utils.py              # SHA-1 IDs, thumbnails, metadata helpers
├── ui/
│   ├── index.html            # Single-page app shell
│   ├── style.css             # Dark glassmorphism styles
│   └── app.js                # Drag-drop, search, lightbox logic
├── tests/
│   ├── test_extractor.py
│   └── test_api.py
├── download_coco.py          # COCO val2017 dataset downloader
├── smoke_test.py             # Quick end-to-end health check
├── docker-compose.yml        # Full-stack Docker Compose config
├── Dockerfile.api            # API service Dockerfile
├── requirements.txt
└── .env.example              # All configurable environment variables
```

---

## ⚡ Quick Start (Local)

### Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.10+ |
| CUDA GPU | GTX 3060 6 GB or better *(CPU works, slower)* |
| Docker Desktop | For Qdrant remote mode |

---

### Step 1 — Clone & install dependencies

```bash
git clone https://github.com/<your-username>/cbir-engine.git
cd cbir-engine

pip install -r requirements.txt

# For CUDA 12.x PyTorch (recommended for GPU):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Step 2 — Configure environment

```bash
copy .env.example .env   # Windows
# cp .env.example .env   # macOS / Linux
```

Edit `.env` if needed — the defaults work out of the box.

### Step 3 — Start Qdrant

```bash
docker compose up qdrant -d
```

> **No Docker?** Set `QDRANT_MODE=local` in `.env` — Qdrant will use on-disk persistent storage at `./qdrant_data`. No container required.

### Step 4 — Download COCO val2017 dataset (~1 GB)

```bash
python download_coco.py --out ./data/images
```

### Step 5 — Ingest images into the vector index

```bash
python -m ingestion.ingest --source ./data/images/val2017 --batch-size 64
```

> First run downloads CLIP weights (~1.7 GB). Subsequent runs resume from checkpoint automatically.

### Step 6 — Start the API + UI

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser — drag an image and search! 🎉

---

## 🐳 Docker (Full Stack)

Spin up the complete stack (Qdrant + API + UI) with a single command:

```bash
docker compose up --build
```

| Service | URL |
|---------|-----|
| API + UI | http://localhost:8000 |
| Qdrant Dashboard | http://localhost:6333/dashboard |

---

## ⚙️ Configuration

All settings are controlled via the `.env` file (see [`.env.example`](.env.example)):

| Variable | Default | Description |
|----------|---------|-------------|
| `QDRANT_MODE` | `remote` | `remote` (Docker) or `local` (on-disk, no Docker) |
| `QDRANT_HOST` | `localhost` | Qdrant hostname (remote mode) |
| `QDRANT_PORT` | `6333` | Qdrant port (remote mode) |
| `QDRANT_PATH` | `./qdrant_data` | Storage path (local mode) |
| `COLLECTION_NAME` | `cbir_index` | Qdrant collection name |
| `CLIP_MODEL` | `ViT-L-14` | CLIP variant (`ViT-L-14`, `ViT-B-16`, `ViT-B-32`) |
| `CLIP_PRETRAINED` | `openai` | Pretrained weights source |
| `DEVICE` | `cuda` | `cuda` or `cpu` |
| `TOP_K` | `20` | Default number of results per query |
| `RERANK_CANDIDATES` | `50` | ANN fetch size before re-ranking |
| `IMAGES_DIR` | `./data/images` | Path to source images |
| `THUMBNAILS_DIR` | `./data/thumbnails` | Path to generated thumbnails |

---

## 📡 API Reference

### `POST /api/search/by-image`

Upload a query image and retrieve the most visually similar images.

**Request** — `multipart/form-data`

| Parameter | Type | Description |
|-----------|------|-------------|
| `file` | file | Query image (`.jpg`, `.png`, `.webp`) |
| `k` | query int | Number of results to return *(default: 20)* |

**Example**

```bash
curl -X POST "http://localhost:8000/api/search/by-image?k=10" \
     -F "file=@query.jpg"
```

**Response `200 OK`**

```json
{
  "query_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "total_results": 10,
  "results": [
    {
      "id": "a3f2c1d4e5b6...",
      "score": 0.9213,
      "thumbnail_url": "/thumbnails/a3f2c1d4.jpg",
      "image_url": "/images/000000123456.jpg",
      "metadata": {
        "filename": "000000123456.jpg",
        "width": 640,
        "height": 480
      }
    }
  ]
}
```

---

### `GET /api/index/stats`

Returns the current state of the vector index.

**Example**

```bash
curl http://localhost:8000/api/index/stats
```

**Response `200 OK`**

```json
{
  "collection": "cbir_index",
  "total_vectors": 5000,
  "model": "ViT-L-14",
  "embed_dim": 768,
  "qdrant_status": "green"
}
```

---

## 🧪 Testing

```bash
# Run the full test suite
pytest tests/ -v

# Quick smoke test (API must be running)
python smoke_test.py
```

---

## 📊 Performance

Benchmarked on an **NVIDIA GTX 3060 6 GB** with 5,000 COCO images:

| Metric | Value |
|--------|-------|
| Ingestion speed | ~300 images / sec |
| Query latency (end-to-end) | < 100 ms |
| Index size (5 K images) | ~30 MB |
| VRAM usage during inference | ~2.3 GB (fp16) |

---

## 🤝 Contributing

Contributions are welcome! Please open an issue first to discuss major changes.

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m "feat: add my feature"`
4. Push and open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Built with ❤️ using [OpenCLIP](https://github.com/mlfoundations/open_clip) · [Qdrant](https://qdrant.tech/) · [FastAPI](https://fastapi.tiangolo.com/)

</div>

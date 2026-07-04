"""
FastAPI application entry point.
"""

from __future__ import annotations

# Load .env FIRST — before any other import reads os.getenv()
from dotenv import load_dotenv
load_dotenv()

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import search, index as index_route
from api.services import embedder  # warm-up import


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load the CLIP model before serving the first request."""
    print("[Startup] Warming up CLIP model ...")
    embedder.get_extractor()
    print("[Startup] CLIP model ready.")
    yield
    print("[Shutdown] Cleaning up ...")


app = FastAPI(
    title="CBIR Engine",
    description="Content-Based Image Retrieval using CLIP ViT-L/14",
    version="1.0.0",
    lifespan=lifespan,
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── API Routers ──────────────────────────────────────────────────────────────
app.include_router(search.router)
app.include_router(index_route.router)

# ─── Static file serving ──────────────────────────────────────────────────────
THUMBS_DIR = Path(os.getenv("THUMBNAILS_DIR", "./data/thumbnails"))
IMAGES_DIR = Path(os.getenv("IMAGES_DIR", "./data/images"))

THUMBS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/thumbnails", StaticFiles(directory=str(THUMBS_DIR)), name="thumbnails")
app.mount("/images",     StaticFiles(directory=str(IMAGES_DIR)), name="images")
app.mount("/",           StaticFiles(directory="ui", html=True),  name="ui")

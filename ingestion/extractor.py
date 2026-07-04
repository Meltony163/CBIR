"""
Feature extractor using OpenAI CLIP ViT-L/14 in fp16.
Produces 768-d L2-normalised embeddings for image-to-image retrieval.
"""

from __future__ import annotations

import os
import torch
import open_clip
import numpy as np
from PIL import Image
from typing import List, Union


class CLIPExtractor:
    """
    Wraps OpenCLIP ViT-L/14 for image embedding extraction.

    - Runs on CUDA in fp16 by default (requires ~2.3 GB VRAM).
    - Falls back to CPU fp32 automatically when CUDA is unavailable.
    - Returns L2-normalised float32 numpy arrays (768-d).
    """

    EMBED_DIM = 768  # ViT-L/14 visual embedding dimension

    def __init__(
        self,
        model_name: str = "ViT-L-14",
        pretrained: str = "openai",
        device: str | None = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        print(f"[Extractor] Loading {model_name} ({pretrained}) on {self.device} ...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        # Use fp16 on GPU for speed & memory savings
        if self.device.type == "cuda":
            self.model = self.model.half()

        print(f"[Extractor] Ready — embedding dim: {self.EMBED_DIM}")

    @torch.no_grad()
    def embed_images(
        self,
        images: List[Union[Image.Image, str]],
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        Embed a list of PIL Images or file paths.

        Returns
        -------
        np.ndarray  shape (N, 768), dtype float32, L2-normalised
        """
        all_embeddings: list[np.ndarray] = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            pil_batch = []
            for item in batch:
                if isinstance(item, str):
                    img = Image.open(item).convert("RGB")
                else:
                    img = item.convert("RGB")
                pil_batch.append(self.preprocess(img))

            tensor = torch.stack(pil_batch).to(self.device)
            if self.device.type == "cuda":
                tensor = tensor.half()

            features = self.model.encode_image(tensor)  # (B, 768)
            features = features.float()                 # back to fp32
            features = torch.nn.functional.normalize(features, dim=-1)
            all_embeddings.append(features.cpu().numpy())

        return np.vstack(all_embeddings).astype(np.float32)

    @torch.no_grad()
    def embed_single(self, image: Union[Image.Image, str]) -> np.ndarray:
        """Convenience wrapper for a single image. Returns shape (768,)."""
        return self.embed_images([image])[0]

"""
PyTorch Dataset that iterates over a folder of images.
Supports jpg, jpeg, png, webp, bmp, tiff.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


class ImageFolderDataset(Dataset):
    """
    Recursively scans *root_dir* for images.

    Each item returned: (PIL.Image, absolute_path_str)
    The transform is applied ONLY for model input; the path is always returned raw.
    """

    def __init__(
        self,
        root_dir: str | Path,
        transform: Optional[Callable] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.paths: list[Path] = sorted(
            p
            for p in self.root_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
        )
        if not self.paths:
            raise RuntimeError(f"No images found under {self.root_dir}")

        print(f"[Dataset] Found {len(self.paths):,} images in {self.root_dir}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, str]:
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, str(path)

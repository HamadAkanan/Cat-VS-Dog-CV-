"""
Dataset Loader & Preprocessing Utilities for Cat vs. Dog Studio.

Supports three sources out of the box:
  1. 'kaggle'      — Downloads via `kagglehub` (recommended in Colab).
                     Default: 'bhavikjikadara/dog-and-cat-classification-dataset' (~25k images).
  2. 'huggingface' — Downloads via `datasets` library.
                     Default: 'microsoft/cats_vs_dogs' (~23.4k images) or 'Bingsu/Cat_and_Dog'.
  3. 'local'       — Reads an existing folder containing `Cat/` (or `cats/`) and `Dog/` (or `dogs/`).
                     Ideal for Kaggle Notebooks (/kaggle/input/...) or pre-downloaded folders.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_kaggle_dataset(
    slug: str = "bhavikjikadara/dog-and-cat-classification-dataset",
) -> Path:
    """Download a Kaggle dataset via kagglehub (no manual zip upload required)."""
    import kagglehub

    path = kagglehub.dataset_download(slug)
    return Path(path)


def export_huggingface_dataset(
    repo_id: str = "microsoft/cats_vs_dogs",
    out_dir: str = "data/hf_cats_vs_dogs",
    max_per_class: int | None = None,
) -> Path:
    """Download a Hugging Face dataset and save it as clean Cat/ and Dog/ folders."""
    from datasets import load_dataset

    out = Path(out_dir)
    cat_dir = out / "Cat"
    dog_dir = out / "Dog"
    cat_dir.mkdir(parents=True, exist_ok=True)
    dog_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(repo_id, split="train")
    counts = {0: 0, 1: 0}
    for idx, row in enumerate(ds):
        label = int(row["labels"])
        if label not in (0, 1):
            continue
        if max_per_class and counts[label] >= max_per_class:
            if all(c >= max_per_class for c in counts.values()):
                break
            continue
        try:
            img = row["image"].convert("RGB")
            target_dir = cat_dir if label == 0 else dog_dir
            img.save(target_dir / f"{idx:06d}.jpg", "JPEG", quality=90)
            counts[label] += 1
        except Exception:
            continue
    return out


def discover_image_paths(root_dir: str | Path) -> Tuple[List[str], List[int], Dict[str, int]]:
    """
    Walk `root_dir` to find Cat (label 0) and Dog (label 1) images.
    Handles common Kaggle structures: PetImages/Cat, train/cats, cats/, Cats/, etc.
    """
    root = Path(root_dir)
    cat_paths: List[str] = []
    dog_paths: List[str] = []

    for dirpath, _, filenames in os.walk(root):
        folder_name = Path(dirpath).name.lower()
        if folder_name in {"cat", "cats"}:
            bucket = cat_paths
        elif folder_name in {"dog", "dogs"}:
            bucket = dog_paths
        else:
            continue

        for fname in filenames:
            if Path(fname).suffix.lower() in IMAGE_EXTS:
                bucket.append(str(Path(dirpath) / fname))

    # Fallback: Kaggle competition style flat filenames (cat.0.jpg / dog.0.jpg)
    if not cat_paths and not dog_paths:
        for p in root.rglob("*"):
            if p.suffix.lower() in IMAGE_EXTS:
                lower = p.name.lower()
                if lower.startswith("cat"):
                    cat_paths.append(str(p))
                elif lower.startswith("dog"):
                    dog_paths.append(str(p))

    cat_paths.sort()
    dog_paths.sort()

    stats = {
        "cat_raw": len(cat_paths),
        "dog_raw": len(dog_paths),
        "total_raw": len(cat_paths) + len(dog_paths),
    }
    paths = cat_paths + dog_paths
    labels = [0] * len(cat_paths) + [1] * len(dog_paths)
    return paths, labels, stats


def filter_corrupt_images(
    paths: List[str], labels: List[int], max_per_class: int | None = None
) -> Tuple[List[str], List[int], int]:
    """Verify images open cleanly and drop corrupt/zero-byte files (e.g., Thumbs.db / bad JPEGs)."""
    clean_paths: List[str] = []
    clean_labels: List[int] = []
    dropped = 0
    counts = {0: 0, 1: 0}

    # Shuffle deterministically before capping
    combined = list(zip(paths, labels))
    rng = random.Random(42)
    rng.shuffle(combined)

    for p, lbl in combined:
        if max_per_class and counts[lbl] >= max_per_class:
            continue
        try:
            if os.path.getsize(p) < 512:
                dropped += 1
                continue
            with Image.open(p) as im:
                im.verify()
            clean_paths.append(p)
            clean_labels.append(lbl)
            counts[lbl] += 1
        except Exception:
            dropped += 1

    return clean_paths, clean_labels, dropped


def split_dataset(
    paths: List[str],
    labels: List[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
):
    """Stratified 70% / 15% / 15% Train / Validation / Test split (DL_Project_Guide)."""
    from sklearn.model_selection import train_test_split

    test_val_ratio = 1.0 - train_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        paths, labels, test_size=test_val_ratio, stratify=labels, random_state=seed
    )
    rel_test = (1.0 - train_ratio - val_ratio) / test_val_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test, stratify=y_temp, random_state=seed
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

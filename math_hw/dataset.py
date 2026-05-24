"""Загрузка dataset_1/3 (папки по классам), dataset_2 (префикс имени = метка), единый формат."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from math_hw.labels import (
    dataset3_folder_to_canonical,
    parse_dataset2_stem,
    raw_label_to_canonical,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _list_images_in_class_dir(class_dir: Path) -> list[Path]:
    out: list[Path] = []
    if not class_dir.is_dir():
        return out
    for p in class_dir.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."):
            out.append(p)
    return out


def _collect_from_class_folders(root: Path | None, class_to_idx: dict[str, int]) -> list[tuple[Path, int]]:
    rows: list[tuple[Path, int]] = []
    if not root or not root.is_dir():
        return rows
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue
        label = class_dir.name
        if label not in class_to_idx:
            continue
        idx = class_to_idx[label]
        for img_path in _list_images_in_class_dir(class_dir):
            rows.append((img_path, idx))
    return rows


def _collect_from_dataset2_folders(root: Path | None, class_to_idx: dict[str, int]) -> list[tuple[Path, int]]:
    """Подпапки dataset_2 (например eq/): имя папки → каноническая метка."""
    rows: list[tuple[Path, int]] = []
    if not root or not root.is_dir():
        return rows
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue
        label = raw_label_to_canonical(class_dir.name)
        if label not in class_to_idx:
            continue
        idx = class_to_idx[label]
        for img_path in _list_images_in_class_dir(class_dir):
            rows.append((img_path, idx))
    return rows


def _collect_from_dataset3_folders(root: Path | None, class_to_idx: dict[str, int]) -> list[tuple[Path, int]]:
    """Папки dataset_3: имя папки сопоставляется с каноном dataset_1 (add, sub, …)."""
    rows: list[tuple[Path, int]] = []
    if not root or not root.is_dir():
        return rows
    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue
        label = dataset3_folder_to_canonical(class_dir.name)
        if label not in class_to_idx:
            continue
        idx = class_to_idx[label]
        for img_path in _list_images_in_class_dir(class_dir):
            rows.append((img_path, idx))
    return rows


def collect_samples(
    dataset_1_root: Path | None,
    dataset_2_root: Path | None,
    class_to_idx: dict[str, int],
    dataset_3_root: Path | None = None,
) -> list[tuple[Path, int]]:
    rows: list[tuple[Path, int]] = []
    rows.extend(_collect_from_class_folders(dataset_1_root, class_to_idx))
    rows.extend(_collect_from_dataset3_folders(dataset_3_root, class_to_idx))

    rows.extend(_collect_from_dataset2_folders(dataset_2_root, class_to_idx))
    if dataset_2_root and dataset_2_root.is_dir():
        for p in sorted(dataset_2_root.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            raw = parse_dataset2_stem(p.stem)
            canon = raw_label_to_canonical(raw)
            if canon not in class_to_idx:
                continue
            rows.append((p, class_to_idx[canon]))
    return rows


def stratified_split(
    rows: list[tuple[Path, int]],
    val_ratio: float,
    seed: int,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    by_class: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for r in rows:
        by_class[r[1]].append(r)
    rng = random.Random(seed)
    train: list[tuple[Path, int]] = []
    val: list[tuple[Path, int]] = []
    for cls, items in by_class.items():
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_ratio))) if len(items) > 1 else 0
        if len(items) == 1:
            n_val = 0
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def load_image_gray(path: Path, image_size: int) -> np.ndarray:
    """float32 [H,W] в диапазоне [0, 1], размер image_size x image_size."""
    img = Image.open(path).convert("L")
    img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


class UnifiedSymbolDataset(Dataset):
    """Один элемент: тензор [1, H, W] и индекс класса."""

    def __init__(
        self,
        rows: list[tuple[Path, int]],
        image_size: int = 64,
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        augment: bool = False,
    ):
        self.rows = rows
        self.image_size = image_size
        self.transform = transform
        self.augment = augment
        # Слегка двигаем/масштабируем штрихи — модель меньше зацикливается на одном начертании.
        self._aug = T.RandomAffine(
            degrees=12,
            translate=(0.07, 0.07),
            scale=(0.88, 1.12),
            fill=255,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        import torch

        path, y = self.rows[i]
        x = load_image_gray(path, self.image_size)
        if self.augment:
            u8 = (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)
            pil = Image.fromarray(u8, mode="L")
            pil = self._aug(pil)
            x = np.asarray(pil, dtype=np.float32) / 255.0
        if self.transform is not None:
            x = self.transform(x)
        t = torch.from_numpy(x).unsqueeze(0)
        return t, int(y)

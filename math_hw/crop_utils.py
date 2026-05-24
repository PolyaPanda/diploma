"""Подготовка кропов символов перед подачей в CNN."""

from __future__ import annotations

import cv2
import numpy as np


def tight_ink_bbox(
    gray: np.ndarray,
    ink: np.ndarray | None = None,
    pad_ratio: float = 0.1,
) -> np.ndarray:
    """Обрезает поля вокруг штрихов; ink — маска 0/255 того же размера."""
    if ink is not None and ink.shape == gray.shape:
        mask = ink > 0
    else:
        _, binr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = binr > 0
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return gray
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    side = max(y1 - y0, x1 - x0)
    pad = max(2, int(side * pad_ratio))
    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(gray.shape[0] - 1, y1 + pad)
    x1 = min(gray.shape[1] - 1, x1 + pad)
    return gray[y0 : y1 + 1, x0 : x1 + 1]


def letterbox_gray(
    gray: np.ndarray,
    size: int = 64,
    margin: float = 0.12,
    fill: int = 255,
) -> np.ndarray:
    """Вписывает символ в квадрат без искажения пропорций (как отдельный знак в датасете)."""
    h, w = gray.shape[:2]
    if h < 1 or w < 1:
        return np.full((size, size), fill, dtype=np.uint8)
    inner = size * (1.0 - 2.0 * margin)
    scale = min(inner / w, inner / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size), fill, dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def prepare_symbol_tensor_input(
    gray_crop: np.ndarray,
    ink_crop: np.ndarray | None = None,
    image_size: int = 64,
) -> np.ndarray:
    """float32 [H,W] в [0,1] для модели."""
    u8 = np.clip(tight_ink_bbox(gray_crop, ink_crop), 0, 255).astype(np.uint8)
    boxed = letterbox_gray(u8, size=image_size)
    return np.asarray(boxed, dtype=np.float32) / 255.0

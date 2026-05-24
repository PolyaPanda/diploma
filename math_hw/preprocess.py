"""Предобработка фото/сканов: цветные маркеры, цветная ручка → чёрные штрихи на белом."""

from __future__ import annotations

import cv2
import numpy as np


def image_has_colored_ink(bgr: np.ndarray, sat_thresh: int = 40) -> bool:
    """True, если на снимке заметны насыщенные (не серые) штрихи."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    colored = (s > sat_thresh) & (v < 250)
    if colored.sum() < 80:
        return False
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(colored.sum()) > float((gray < 200).sum()) * 0.15


def extract_ink_mask(bgr: np.ndarray) -> np.ndarray:
    """
    Маска штрихов (uint8 0/255): цветные маркеры + тёмные чернила/карандаш.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    colored = ((s > 40) & (v < 250)).astype(np.uint8) * 255
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.bitwise_or(colored, dark)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return ink


def normalize_strokes_gray(bgr: np.ndarray, ink_mask: np.ndarray | None = None) -> np.ndarray:
    """Светлый фон 255, тёмные штрихи 0 — как в обучающих PNG датасета."""
    if ink_mask is None:
        ink_mask = extract_ink_mask(bgr)
    gray = np.full(bgr.shape[:2], 255, dtype=np.uint8)
    gray[ink_mask > 0] = 0
    return gray


def preprocess_bgr(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Возвращает (BGR для отображения, grayscale для сегментации/модели, colored_input).
    """
    ink = extract_ink_mask(bgr)
    gray = normalize_strokes_gray(bgr, ink)
    colored = image_has_colored_ink(bgr)
    display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return display, gray, colored


def find_ink_bands(ink: np.ndarray, min_row_pixels: int = 40) -> list[tuple[int, int]]:
    """Горизонтальные полосы с текстом (основная строка, степень, …)."""
    row = (ink > 0).sum(axis=1)
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y, cnt in enumerate(row):
        if cnt >= min_row_pixels and not in_band:
            start = y
            in_band = True
        elif cnt < min_row_pixels and in_band:
            if y - start >= 4:
                bands.append((start, y))
            in_band = False
    if in_band and len(row) - start >= 4:
        bands.append((start, len(row)))
    return bands

"""Геометрия штрихов: когда делить бокс, а когда оставить одним символом."""

from __future__ import annotations

import cv2
import numpy as np

from math_hw.equals_heuristic import crop_looks_like_equals


def _count_runs(values: np.ndarray, thr: float, min_len: int) -> list[tuple[int, int]]:
    active = values >= thr
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for i, a in enumerate(active):
        if a and not in_run:
            start = i
            in_run = True
        elif not a and in_run:
            if i - start >= min_len:
                runs.append((start, i))
            in_run = False
    if in_run and len(active) - start >= min_len:
        runs.append((start, len(active)))
    return runs


def ink_mask_from_gray(gray_u8: np.ndarray) -> np.ndarray:
    _, binary = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def should_split_side_by_side_digits(
    gray_u8: np.ndarray,
    ink_u8: np.ndarray | None = None,
    min_width: int = 26,
) -> bool:
    """
    True только для двух цифр в одном контуре (81, 12), не для «=», «+», «-».
    """
    if gray_u8.size == 0:
        return False
    if crop_looks_like_equals(gray_u8):
        return False
    h, w = gray_u8.shape[:2]
    if w < min_width or w < 1.38 * max(h, 1):
        return False
    ink = ink_u8 if ink_u8 is not None else ink_mask_from_gray(gray_u8)
    col = (ink > 0).sum(axis=0).astype(np.float32)
    if col.max() < 2:
        return False
    col_runs = _count_runs(col, col.max() * 0.14, max(4, int(w * 0.06)))
    if len(col_runs) < 2:
        return False
    row = (ink > 0).sum(axis=1).astype(np.float32)
    row_runs = _count_runs(row, row.max() * 0.35, max(2, int(h * 0.06)))
    # «=»: две горизонтальные полосы, ширина умеренная.
    if len(row_runs) >= 2 and w < 1.9 * max(h, 1):
        return False
    # Две колонки должны быть похожи по «весу» (не обрезок с одной чертой).
    masses = [float(col[a:b].sum()) for a, b in col_runs]
    if min(masses) < 0.22 * max(masses):
        return False
    return True

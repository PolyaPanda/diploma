"""Эвристика «две горизонтальные черты» для отличия = от −."""

from __future__ import annotations

import cv2
import numpy as np


def crop_looks_like_equals(gray_u8: np.ndarray) -> bool:
    """
    True, если на кропе видны две отдельные горизонтальные штриховки (=),
    а не одна (−). Используется при пост-обработке, если CNN путает eq и sub.
    """
    if gray_u8.size == 0:
        return False
    h, _w = gray_u8.shape[:2]
    _, binary = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    row_ink = (binary > 0).sum(axis=1)
    if row_ink.max() < 2:
        return False
    thr = row_ink.max() * 0.35
    active = row_ink >= thr
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for i, a in enumerate(active):
        if a and not in_run:
            start = i
            in_run = True
        elif not a and in_run:
            runs.append((start, i))
            in_run = False
    if in_run:
        runs.append((start, len(active)))
    min_run = max(2, int(h * 0.06))
    runs = [r for r in runs if r[1] - r[0] >= min_run]
    if len(runs) < 2:
        return False
    masses = [float(row_ink[a:b].sum()) for a, b in runs]
    order = sorted(range(len(runs)), key=lambda i: masses[i], reverse=True)[:2]
    top, bot = sorted([runs[order[0]], runs[order[1]]], key=lambda r: r[0])
    gap = bot[0] - top[1]
    if gap < max(2, int(h * 0.08)):
        return False
    stroke_h = (top[1] - top[0]) + (bot[1] - bot[0])
    if stroke_h > h * 0.85:
        return False
    return True

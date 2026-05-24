"""Грубая сегментация символов на строке: контуры после бинаризации."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from math_hw.ink_geometry import should_split_side_by_side_digits


@dataclass
class SymbolBox:
    x: int
    y: int
    w: int
    h: int
    crop: np.ndarray  # uint8 grayscale, буква на тёмном или светлом — как в исходнике


def _horizontal_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax2, bx2 = a[0] + a[2], b[0] + b[2]
    overlap = min(ax2, bx2) - max(a[0], b[0])
    if overlap <= 0:
        return 0.0
    return overlap / max(1, min(a[2], b[2]))


def _vertical_gap(upper: tuple[int, int, int, int], lower: tuple[int, int, int, int]) -> int:
    return max(0, lower[1] - (upper[1] + upper[3]))


def _should_merge_stacked(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """
    Склеивает две горизонтальные штриховки одного знака (=, :, …).
    Не объединяет соседние символы по горизонтали.
    """
    if a[1] <= b[1]:
        upper, lower = a, b
    else:
        upper, lower = b, a
    if upper[1] + upper[3] > lower[1]:
        return False
    gap = _vertical_gap(upper, lower)
    merged_h = (lower[1] + lower[3]) - upper[1]
    if gap > merged_h * 0.75:
        return False
    if _horizontal_overlap_ratio(upper, lower) < 0.4:
        return False
    if merged_h > max(upper[3], lower[3]) * 7:
        return False
    return True


def _union_box(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x0 = min(a[0], b[0])
    y0 = min(a[1], b[1])
    x1 = max(a[0] + a[2], b[0] + b[2])
    y1 = max(a[1] + a[3], b[1] + b[3])
    return (x0, y0, x1 - x0, y1 - y0)


def _vertical_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ay2, by2 = a[1] + a[3], b[1] + b[3]
    overlap = min(ay2, by2) - max(a[1], b[1])
    if overlap <= 0:
        return 0.0
    return overlap / max(1, min(a[3], b[3]))


def _should_merge_horizontal(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """
    Склеивает соседние фрагменты одной цифры (4, 8, …), если маска разорвала их по вертикали.
    Не склеивает далёкие символы одной строки.
    """
    if a[0] > b[0]:
        a, b = b, a
    gap = b[0] - (a[0] + a[2])
    if gap > max(24, int(0.6 * min(a[2], b[2]))):
        return False
    if _vertical_overlap_ratio(a, b) < 0.38:
        return False
    merged_w = (b[0] + b[2]) - a[0]
    if merged_w > 95:
        return False
    # Две отдельные цифры (81, 12, …) — не склеивать.
    if (
        gap <= 22
        and a[2] >= 12
        and b[2] >= 12
        and a[3] >= 16
        and b[3] >= 16
        and merged_w >= 28
    ):
        return False
    return True


def _merge_adjacent_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if len(boxes) < 2:
        return boxes
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        merged.sort(key=lambda b: b[0])
        out: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if _should_merge_horizontal(cur, merged[j]):
                    cur = _union_box(cur, merged[j])
                    used[j] = True
                    changed = True
            used[i] = True
            out.append(cur)
        merged = out
    return merged


def _merge_stacked_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    if len(boxes) < 2:
        return boxes
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            cur = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if _should_merge_stacked(cur, merged[j]):
                    cur = _union_box(cur, merged[j])
                    used[j] = True
                    changed = True
            used[i] = True
            out.append(cur)
        merged = out
    return merged


def _split_wide_component(
    ink_roi: np.ndarray,
    x: int,
    y: int,
    min_sub_w: int = 6,
    valley_ratio: float = 0.14,
) -> list[tuple[int, int, int, int]]:
    """Делит широкую связную область по вертикальным «просветам» между символами."""
    col = (ink_roi > 0).sum(axis=0).astype(np.float32)
    if col.max() == 0:
        return []
    thr = col.max() * valley_ratio
    w = ink_roi.shape[1]
    h = ink_roi.shape[0]
    out: list[tuple[int, int, int, int]] = []
    in_seg = False
    start = 0
    for xi in range(w):
        if col[xi] > thr:
            if not in_seg:
                start = xi
                in_seg = True
        elif in_seg:
            if xi - start >= min_sub_w:
                sub = ink_roi[:, start:xi]
                ys = np.where((sub > 0).sum(axis=1) > 0)[0]
                if len(ys):
                    out.append((x + start, y + int(ys[0]), xi - start, int(ys[-1] - ys[0] + 1)))
            in_seg = False
    if in_seg and w - start >= min_sub_w:
        sub = ink_roi[:, start:w]
        ys = np.where((sub > 0).sum(axis=1) > 0)[0]
        if len(ys):
            out.append((x + start, y + int(ys[0]), w - start, int(ys[-1] - ys[0] + 1)))
    return out


def segment_symbols_from_ink(
    gray: np.ndarray,
    ink_mask: np.ndarray,
    min_area: int = 50,
    pad: int = 4,
    split_wide_area: int = 1400,
    split_min_width: int = 52,
) -> list[SymbolBox]:
    """
    Сегментация по маске штрихов (цветные маркеры / предобработка).
    Без сильного вертикального замыкания, чтобы не склеивать строку со степенью.
    """
    h, w = gray.shape[:2]
    ink = ink_mask.copy()
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, n):
        x, y, bw, bh, area = (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_HEIGHT]),
            int(stats[i, cv2.CC_STAT_AREA]),
        )
        if area < min_area:
            continue
        roi_ink = ink[y : y + bh, x : x + bw]
        roi_gray = gray[y : y + bh, x : x + bw]
        if area >= split_wide_area and bw >= split_min_width:
            if should_split_side_by_side_digits(roi_gray, roi_ink):
                subs = _split_wide_component(roi_ink, x, y)
                if len(subs) > 1:
                    boxes.extend(subs)
                    continue
        if should_split_side_by_side_digits(roi_gray, roi_ink):
            subs = _split_wide_component(roi_ink, x, y, valley_ratio=0.12, min_sub_w=5)
            if len(subs) >= 2:
                boxes.extend(subs)
                continue
        boxes.append((x, y, bw, bh))
    boxes = _merge_stacked_boxes(boxes)
    boxes = _merge_adjacent_boxes(boxes)
    boxes.sort(key=lambda b: b[0])
    merged: list[SymbolBox] = []
    for x, y, bw, bh in boxes:
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        crop = gray[y0:y1, x0:x1]
        merged.append(SymbolBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0, crop=crop))
    return merged


def segment_symbols(
    bgr_or_gray: np.ndarray,
    min_area: int = 50,
    pad: int = 4,
    morph_kernel: int = 3,
    ink_mask: np.ndarray | None = None,
) -> list[SymbolBox]:
    """
    Находит прямоугольники символов: Otsu + морфология, внешние контуры, слева направо.
    Рассчитано на тёмные штрихи на светлом фоне (типичная рукопись / скан).
    """
    if ink_mask is not None:
        if bgr_or_gray.ndim == 3:
            gray = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
        else:
            gray = bgr_or_gray
        return segment_symbols_from_ink(gray, ink_mask, min_area=min_area, pad=pad)

    if bgr_or_gray.ndim == 3:
        gray = cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = bgr_or_gray
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    h, w = gray.shape[:2]
    # Тёмные штрихи -> 255 (белые на маске), фон -> 0.
    _, ink_white = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
    ink_white = cv2.morphologyEx(ink_white, cv2.MORPH_CLOSE, k)
    # Вертикальное замыкание: две черты «=» часто не слипаются малым 3×3-ядром.
    v_close = max(3, int(h * 0.05))
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_close))
    ink_white = cv2.morphologyEx(ink_white, cv2.MORPH_CLOSE, k_v)
    contours, _ = cv2.findContours(ink_white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < min_area:
            continue
        boxes.append((x, y, bw, bh))
    boxes = _merge_stacked_boxes(boxes)
    boxes = _merge_adjacent_boxes(boxes)
    boxes.sort(key=lambda b: b[0])
    merged: list[SymbolBox] = []
    for x, y, bw, bh in boxes:
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        crop = gray[y0:y1, x0:x1]
        merged.append(SymbolBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0, crop=crop))
    return merged


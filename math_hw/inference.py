"""Загрузка модели и распознавание по BGR-изображению (OpenCV)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from math_hw.classify import resolve_label
from math_hw.crop_utils import prepare_symbol_tensor_input
from math_hw.display import label_to_ascii_symbol
from math_hw.layout import mark_superscript_indices
from math_hw.model import SymbolCNN
from math_hw.preprocess import extract_ink_mask, find_ink_bands, image_has_colored_ink, preprocess_bgr
from math_hw.segment import SymbolBox, segment_symbols, segment_symbols_from_ink
from math_hw.multi_digit import try_split_wide_digit_box
from math_hw.slide_detect import scan_region


@dataclass
class SymbolPrediction:
    label: str
    confidence: float
    x: int
    y: int
    w: int
    h: int
    is_superscript: bool = False


def load_model(ckpt_path: Path, device: torch.device):
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    names = ckpt["class_names"]
    image_size = int(ckpt.get("image_size", 64))
    model = SymbolCNN(num_classes=len(names))
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, names, image_size


def _segment_preprocessed(
    gray: np.ndarray,
    ink: np.ndarray,
    min_area: int,
) -> list[SymbolBox]:
    """Сегментация по всей области чернил; степень — отдельно, если явно выше строки."""
    h, w = gray.shape[:2]
    ys, xs = np.where(ink > 0)
    if len(ys) == 0:
        return []
    y_lo, y_hi = int(ys.min()), int(ys.max())
    x_lo, x_hi = int(xs.min()), int(xs.max())
    pad = 6
    ya = max(0, y_lo - pad)
    yb = min(h, y_hi + pad)
    xa = max(0, x_lo - pad)
    xb = min(w, x_hi + pad)

    boxes: list[SymbolBox] = []
    for b in segment_symbols_from_ink(gray[ya:yb, xa:xb], ink[ya:yb, xa:xb], min_area=min_area):
        boxes.append(SymbolBox(x=b.x + xa, y=b.y + ya, w=b.w, h=b.h, crop=b.crop))

    # Степень: узкая полоса чернил заметно выше центра формулы
    row = (ink > 0).sum(axis=1)
    y_mid = (y_lo + y_hi) // 2
    for y0, y1 in find_ink_bands(ink, min_row_pixels=max(70, int(w * 0.12))):
        if y1 - y0 > 14 or (y0 + y1) // 2 >= y_mid - 15:
            continue
        if row[y0:y1].max() < 50:
            continue
        for b in segment_symbols_from_ink(gray[y0:y1, :], ink[y0:y1, :], min_area=max(30, min_area // 2)):
            if b.w * b.h < 200:
                continue
            dup = any(abs((b.x + b.w // 2) - (ob.x + ob.w // 2)) < 20 for ob in boxes)
            if not dup:
                boxes.append(SymbolBox(x=b.x, y=b.y + y0, w=b.w, h=b.h, crop=b.crop))
    return boxes


def _needs_scan(box: SymbolBox) -> bool:
    """Сканирование окном только для широких склеенных фрагментов (не для =, 4, …)."""
    if box.w * box.h < 3200:
        return False
    if box.w < 72 or box.h < 40:
        return False
    return box.w / max(box.h, 1) >= 1.15


@torch.no_grad()
def recognize_from_bgr(
    bgr: np.ndarray,
    model: SymbolCNN,
    device: torch.device,
    class_names: list[str],
    image_size: int,
    min_area: int = 80,
    preprocess: bool = True,
) -> tuple[list[SymbolPrediction], np.ndarray, np.ndarray]:
    """
    Сегментация + классификация.
    Возвращает (предсказания, визуализация с рамками BGR, предобработанный BGR для просмотра).
    """
    colored = preprocess and bgr.ndim == 3 and image_has_colored_ink(bgr)
    if colored:
        vis_base, gray, _ = preprocess_bgr(bgr)
        ink = extract_ink_mask(bgr)
        boxes = _segment_preprocessed(gray, ink, min_area)
        work_bgr = vis_base
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        ink = extract_ink_mask(bgr) if bgr.ndim == 3 else (gray < 200).astype(np.uint8) * 255
        boxes = segment_symbols(gray, min_area=min_area)
        work_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if preprocess else bgr.copy()

    idx_to_name = {i: n for i, n in enumerate(class_names)}
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    eq_idx = name_to_idx.get("eq")
    sub_idx = name_to_idx.get("sub")
    vis = work_bgr.copy()
    preds: list[SymbolPrediction] = []
    img_h, img_w = vis.shape[:2]
    # Крупные подписи и рамки на больших снимках; на мелких — не меньше читаемого минимума.
    font_scale = float(max(0.9, min(2.8, min(img_h, img_w) / 220.0)))
    thickness = max(2, int(round(font_scale)))
    rect_thickness = max(2, int(round(font_scale * 1.2)))

    expanded: list[tuple[SymbolBox, str, float]] = []

    for b in boxes:
        if _needs_scan(b):
            hits = scan_region(
                gray, ink, b.x, b.y, b.w, b.h, model, class_names, image_size, device
            )
            if len(hits) >= 3:
                for x, y, bw, bh, lab, c in hits:
                    x0, y0 = max(0, x), max(0, y)
                    crop = gray[y0 : y0 + bh, x0 : x0 + bw]
                    expanded.append((SymbolBox(x=x0, y=y0, w=bw, h=bh, crop=crop), lab, c))
                continue
        if b.w >= 32 and b.w > 1.38 * max(b.h, 1):
            split = try_split_wide_digit_box(
                b, gray, ink, model, class_names, image_size, device, eq_idx, sub_idx, img_w
            )
            if split:
                expanded.extend(split)
                continue
        gray_u8 = np.clip(b.crop, 0, 255).astype(np.uint8)
        ink_crop = ink[b.y : b.y + b.h, b.x : b.x + b.w] if ink is not None else None
        arr = prepare_symbol_tensor_input(gray_u8, ink_crop, image_size=image_size)
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
        logits = model(t)
        prob = torch.softmax(logits, dim=1)[0]
        name, c = resolve_label(
            prob, class_names, b.w, b.h, gray_u8, eq_idx, sub_idx, b.x, img_w
        )
        expanded.append((b, name, c))

    def _keep_box(b: SymbolBox, name: str, c: float) -> bool:
        area = b.w * b.h
        if area < 100 and c < 0.88:
            return False
        if area < 140 and name == "sub" and b.h < 20:
            return False
        return True

    expanded = [t for t in expanded if _keep_box(t[0], t[1], t[2])]
    expanded.sort(key=lambda t: t[0].x)
    script_flags = mark_superscript_indices(
        [(b.x, b.y, b.w, b.h) for b, _, _ in expanded],
        labels=[name for _, name, _ in expanded],
    )
    for (b, name, c), is_sup in zip(expanded, script_flags):
        preds.append(
            SymbolPrediction(
                label=name,
                confidence=c,
                x=b.x,
                y=b.y,
                w=b.w,
                h=b.h,
                is_superscript=is_sup,
            )
        )
        cv2.rectangle(vis, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 180, 0), rect_thickness)
        vis_text = (
            f"^{label_to_ascii_symbol(name)}"
            if is_sup
            else label_to_ascii_symbol(name)
        )
        baseline = int(12 * font_scale)
        ty = b.y - baseline
        if ty < 10:
            ty = b.y + b.h + baseline + 4
        cv2.putText(
            vis,
            vis_text,
            (b.x, min(ty, img_h - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 180, 0),
            thickness,
            cv2.LINE_AA,
        )
    return preds, vis, work_bgr

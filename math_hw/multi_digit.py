"""Две цифры в одном широком кропе — распознавание по половинам."""

from __future__ import annotations

import numpy as np
import torch

from math_hw.classify import resolve_label
from math_hw.crop_utils import prepare_symbol_tensor_input
from math_hw.equals_heuristic import crop_looks_like_equals
from math_hw.ink_geometry import should_split_side_by_side_digits
from math_hw.model import SymbolCNN
from math_hw.segment import SymbolBox


def _classify_crop(
    model: SymbolCNN,
    class_names: list[str],
    image_size: int,
    device: torch.device,
    gray_crop,
    ink_crop,
    eq_idx: int | None,
    sub_idx: int | None,
    box_x: int,
    img_w: int,
    box_w: int,
    box_h: int,
) -> tuple[str, float]:
    arr = prepare_symbol_tensor_input(gray_crop, ink_crop, image_size=image_size)
    t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
    prob = torch.softmax(model(t), dim=1)[0]
    return resolve_label(prob, class_names, box_w, box_h, gray_crop, eq_idx, sub_idx, box_x, img_w)


@torch.no_grad()
def try_split_wide_digit_box(
    box: SymbolBox,
    gray,
    ink,
    model: SymbolCNN,
    class_names: list[str],
    image_size: int,
    device: torch.device,
    eq_idx: int | None,
    sub_idx: int | None,
    img_w: int,
) -> list[tuple[SymbolBox, str, float]] | None:
    """
    Если кроп широкий и похож на «81», пробуем левую/правую половину.
    Возвращает два символа или None (оставить один бокс).
    """
    b = box
    gray_u8 = np.clip(b.crop, 0, 255).astype(np.uint8)
    if b.w < 32 or b.w <= 1.38 * max(b.h, 1):
        return None
    ink_crop = ink[b.y : b.y + b.h, b.x : b.x + b.w] if ink is not None else None
    if crop_looks_like_equals(gray_u8) or not should_split_side_by_side_digits(gray_u8, ink_crop):
        return None
    if ink_crop is not None and (ink_crop > 0).sum() < 40:
        return None
    mid = b.w // 2
    gap = max(2, b.w // 12)
    left_g = b.crop[:, : max(mid, 1)]
    right_g = b.crop[:, min(mid + gap, b.w) :]
    if left_g.size == 0 or right_g.size == 0:
        return None
    left_i = ink_crop[:, : mid] if ink_crop is not None else None
    right_i = ink_crop[:, mid + gap :] if ink_crop is not None else None
    l_lab, l_c = _classify_crop(
        model, class_names, image_size, device, left_g, left_i, eq_idx, sub_idx, b.x, img_w, mid, b.h
    )
    r_lab, r_c = _classify_crop(
        model,
        class_names,
        image_size,
        device,
        right_g,
        right_i,
        eq_idx,
        sub_idx,
        b.x + mid + gap,
        img_w,
        b.w - mid - gap,
        b.h,
    )
    digits = set("0123456789")
    if l_lab not in digits or r_lab not in digits:
        return None
    if l_c < 0.12 or r_c < 0.12:
        return None
    lw = max(8, mid - 2)
    rw = max(8, b.w - mid - gap)
    out: list[tuple[SymbolBox, str, float]] = []
    out.append(
        (
            SymbolBox(x=b.x, y=b.y, w=lw, h=b.h, crop=left_g),
            l_lab,
            l_c,
        )
    )
    out.append(
        (
            SymbolBox(x=b.x + mid + gap, y=b.y, w=rw, h=b.h, crop=right_g),
            r_lab,
            r_c,
        )
    )
    return out

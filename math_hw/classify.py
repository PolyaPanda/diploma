"""Классификация одного кропа: letterbox, эвристики eq/цифры/скобки."""

from __future__ import annotations

import torch

from math_hw.crop_utils import prepare_symbol_tensor_input
from math_hw.equals_heuristic import crop_looks_like_equals


def _digit_names(class_names: list[str]) -> list[str]:
    return [d for d in "0123456789" if d in class_names]


def _paren_names(class_names: list[str]) -> list[str]:
    return [p for p in ("(", ")") if p in class_names]


def resolve_label(
    prob: torch.Tensor,
    class_names: list[str],
    box_w: int,
    box_h: int,
    gray_crop_u8,
    eq_idx: int | None,
    sub_idx: int | None,
    box_x: int = 0,
    img_w: int = 0,
) -> tuple[str, float]:
    """Выбор метки с учётом пропорций бокса и конкурирующих классов."""
    idx_to_name = {i: n for i, n in enumerate(class_names)}
    pred_idx = int(prob.argmax(dim=0).item())
    name = idx_to_name[pred_idx]
    conf = float(prob[pred_idx].item())

    if (
        eq_idx is not None
        and sub_idx is not None
        and name == "sub"
        and crop_looks_like_equals(gray_crop_u8)
    ):
        return "eq", float(prob[eq_idx].item())

    aspect = box_h / max(box_w, 1)
    cx = box_x + box_w / 2.0

    if aspect > 3.2 and box_w <= 55:
        parens = _paren_names(class_names)
        if parens:
            pidx = [class_names.index(p) for p in parens]
            sub = prob[pidx]
            pi = int(sub.argmax().item())
            p_conf = float(sub[pi].item())
            if img_w > 0:
                if cx < img_w * 0.28 and "(" in parens:
                    i = parens.index("(")
                    return "(", max(p_conf, float(sub[i].item()), 0.55)
                if cx > img_w * 0.55 and ")" in parens:
                    i = parens.index(")")
                    return ")", max(p_conf, float(sub[i].item()), 0.55)
            if p_conf > 0.35:
                return parens[pi], p_conf
            if p_conf > 0.008 and name in (*_digit_names(class_names), "x", "y", "z"):
                return parens[pi], max(p_conf, 0.45)

    digits = _digit_names(class_names)
    if digits and aspect > 1.05 and box_w <= 72:
        didx = [class_names.index(d) for d in digits]
        sub = prob[didx]
        di = int(sub.argmax().item())
        d_name = digits[di]
        d_conf = float(sub[di].item())
        if d_conf > 0.1 and (name not in digits or d_conf >= conf * 0.35):
            return d_name, d_conf

    return name, conf

"""Сканирование окном по крупной связной области, если контуры склеились."""

from __future__ import annotations

import numpy as np
import torch

from math_hw.classify import resolve_label
from math_hw.crop_utils import prepare_symbol_tensor_input
from math_hw.model import SymbolCNN
from math_hw.segment import SymbolBox


def _nms_by_center(
    hits: list[tuple[int, int, int, int, str, float]],
    min_dist: int,
) -> list[tuple[int, int, int, int, str, float]]:
    hits = sorted(hits, key=lambda h: h[0] + h[2] // 2)
    out: list[tuple[int, int, int, int, str, float]] = []
    for h in hits:
        cx = h[0] + h[2] // 2
        if out:
            ocx = out[-1][0] + out[-1][2] // 2
            if cx - ocx < min_dist:
                if h[5] > out[-1][5]:
                    out[-1] = h
                continue
        out.append(h)
    return out


@torch.no_grad()
def scan_region(
    gray: np.ndarray,
    ink: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    model: SymbolCNN,
    class_names: list[str],
    image_size: int,
    device: torch.device,
    min_conf: float = 0.78,
    min_ink_frac: float = 0.05,
) -> list[tuple[int, int, int, int, str, float]]:
    roi_g = gray[y : y + h, x : x + w]
    roi_i = ink[y : y + h, x : x + w]
    side = int(np.clip(max(h, w * 0.35), 32, min(80, w, h)))
    stride = max(10, side // 3)
    hits: list[tuple[int, int, int, int, str, float]] = []
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    eq_idx = name_to_idx.get("eq")
    sub_idx = name_to_idx.get("sub")

    for dy in range(0, max(1, h - side + 1), stride):
        for dx in range(0, max(1, w - side + 1), stride):
            sub_i = roi_i[dy : dy + side, dx : dx + side]
            if float((sub_i > 0).mean()) < min_ink_frac:
                continue
            sub_g = roi_g[dy : dy + side, dx : dx + side]
            arr = prepare_symbol_tensor_input(sub_g, sub_i, image_size=image_size)
            t = torch.from_numpy(arr).view(1, 1, image_size, image_size).to(device)
            prob = torch.softmax(model(t), dim=1)[0]
            lab, c = resolve_label(
                prob, class_names, side, side, sub_g, eq_idx, sub_idx, x + dx, gray.shape[1]
            )
            if c < min_conf:
                continue
            hits.append((x + dx, y + dy, side, side, lab, c))

    return _nms_by_center(hits, min_dist=max(14, side // 2))


def boxes_from_scan_hits(
    gray: np.ndarray,
    hits: list[tuple[int, int, int, int, str, float]],
    pad: int = 2,
) -> list[SymbolBox]:
    h_img, w_img = gray.shape[:2]
    out: list[SymbolBox] = []
    for x, y, bw, bh, _lab, _c in hits:
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w_img, x + bw + pad)
        y1 = min(h_img, y + bh + pad)
        out.append(SymbolBox(x=x0, y=y0, w=x1 - x0, h=y1 - y0, crop=gray[y0:y1, x0:x1]))
    return out

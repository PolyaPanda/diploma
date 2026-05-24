#!/usr/bin/env python3
"""Сегментация строки с формулой и распознавание каждого символа."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

from math_hw.display import label_to_symbol
from math_hw.layout import labels_to_latex_with_scripts, labels_to_plain_with_scripts
from math_hw.inference import load_model, recognize_from_bgr


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Распознавание по изображению формулы")
    ap.add_argument("image", type=Path, help="Путь к изображению (строка с символами)")
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints" / "symbol_cnn.pt",
    )
    ap.add_argument("--min-area", type=int, default=80)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Нет чекпоинта {args.checkpoint}. Сначала запустите: python train.py")

    model, class_names, image_size = load_model(args.checkpoint, device)

    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Не удалось прочитать изображение: {args.image}")

    preds, _, _ = recognize_from_bgr(bgr, model, device, class_names, image_size, min_area=args.min_area)
    if not preds:
        print("Сегментация не нашла символов. Попробуйте другое изображение или --min-area.")
        return

    for p in preds:
        sym = label_to_symbol(p.label)
        print(f"box ({p.x},{p.y}) {p.w}x{p.h}  ->  {sym!r}  (class={p.label!r}, p={p.confidence:.3f})")
    labels = [p.label for p in preds]
    script_flags = [p.is_superscript for p in preds]
    print("Выражение (символы):", labels_to_plain_with_scripts(labels, script_flags))
    print("LaTeX:", labels_to_latex_with_scripts(labels, script_flags))


if __name__ == "__main__":
    main()

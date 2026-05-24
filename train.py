#!/usr/bin/env python3
"""Обучение классификатора на dataset_1, dataset_2 и/или dataset_3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from math_hw.dataset import UnifiedSymbolDataset, collect_samples, stratified_split
from math_hw.labels import (
    dataset3_folder_to_canonical,
    discover_classes,
    label_index_map,
    parse_dataset2_stem,
    raw_label_to_canonical,
)
from math_hw.model import SymbolCNN


def build_class_weights(
    train_rows: list[tuple[Path, int]],
    num_classes: int,
    class_names: list[str],
    boosts: dict[str, float] | None,
) -> torch.Tensor:
    """
    Обратная частота по train + доп. коэффициенты для выбранных классов.
    """
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for _, yi in train_rows:
        counts[int(yi)] += 1.0
    w = counts.sum() / (counts.clamp(min=1.0) * float(num_classes))
    if boosts:
        for ci, name in enumerate(class_names):
            if name in boosts:
                w[ci] *= float(boosts[name])
    w = w * (float(num_classes) / w.sum())
    return w.float()


def parse_boosts(items: list[str] | None) -> dict[str, float]:
    """
    Парсит повторяемый аргумент:
      --boost sub=4 --boost eq=6 --boost dec=0.7
    """
    out: dict[str, float] = {}
    if not items:
        return out
    for s in items:
        if "=" not in s:
            raise SystemExit(f"Неверный формат --boost {s!r}. Нужно like: sub=4")
        k, v = s.split("=", 1)
        k = k.strip()
        if not k:
            raise SystemExit(f"Неверный формат --boost {s!r}: пустое имя класса")
        try:
            out[k] = float(v)
        except ValueError:
            raise SystemExit(f"Неверный формат --boost {s!r}: {v!r} не число")
    return out


def discover_classes_selected(
    mode: str, dataset_1_root: Path, dataset_2_root: Path, dataset_3_root: Path
) -> list[str]:
    """
    mode:
      - 'dataset_1'  -> классы только из папок dataset_1
      - 'dataset_2'  -> классы только из префиксов имён dataset_2 (с нормализацией plus->add и т.д.)
      - 'dataset_3'  -> классы только из папок dataset_3 (имя папки = метка, как в dataset_1)
      - 'both'       -> dataset_1 + dataset_2
      - 'all'        -> dataset_1 + dataset_2 + dataset_3
    """
    if mode == "both":
        return discover_classes(dataset_1_root, dataset_2_root, None)
    if mode == "all":
        return discover_classes(dataset_1_root, dataset_2_root, dataset_3_root)

    names: set[str] = set()
    if mode == "dataset_1":
        if dataset_1_root.is_dir():
            for p in dataset_1_root.iterdir():
                if p.is_dir() and not p.name.startswith("."):
                    names.add(p.name)
    elif mode == "dataset_2":
        if dataset_2_root.is_dir():
            for p in dataset_2_root.iterdir():
                if p.is_dir() and not p.name.startswith("."):
                    names.add(raw_label_to_canonical(p.name))
                elif p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    raw = parse_dataset2_stem(p.stem)
                    names.add(raw_label_to_canonical(raw))
    elif mode == "dataset_3":
        if dataset_3_root.is_dir():
            for p in dataset_3_root.iterdir():
                if p.is_dir() and not p.name.startswith("."):
                    names.add(dataset3_folder_to_canonical(p.name))
    else:
        raise ValueError(f"Неизвестный режим --dataset: {mode}")

    return sorted(names, key=lambda s: (len(s) > 1, s))


def main():
    ap = argparse.ArgumentParser(description="Обучение CNN по рукописным символам")
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets",
        help="Каталог с dataset_1, dataset_2, dataset_3",
    )
    ap.add_argument(
        "--dataset",
        choices=["dataset_1", "dataset_2", "dataset_3", "both", "all"],
        default="both",
        help="Источник(и): dataset_1/2/3 по отдельности, both=1+2, all=1+2+3.",
    )
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints",
    )
    ap.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Отключить взвешенную CrossEntropy (по умолчанию веса включены).",
    )
    ap.add_argument(
        "--boost",
        action="append",
        default=[],
        metavar="CLASS=K",
        help="Доп. множитель веса для конкретного класса. Можно повторять: --boost sub=4 --boost eq=6",
    )
    ap.add_argument(
        "--no-augment",
        action="store_true",
        help="Отключить аугментацию на train (поворот/сдвиг/масштаб).",
    )
    args = ap.parse_args()

    d1 = args.data_root / "dataset_1"
    d2 = args.data_root / "dataset_2"
    d3 = args.data_root / "dataset_3"
    class_names = discover_classes_selected(args.dataset, d1, d2, d3)
    class_to_idx = label_index_map(class_names)
    d1_use = d1 if args.dataset in ("dataset_1", "both", "all") else None
    d2_use = d2 if args.dataset in ("dataset_2", "both", "all") else None
    d3_use = d3 if args.dataset in ("dataset_3", "all") else None
    all_rows = collect_samples(d1_use, d2_use, class_to_idx, d3_use)
    if not all_rows:
        raise SystemExit("Нет ни одного образца. Проверьте пути к датасетам и режим --dataset.")

    train_rows, val_rows = stratified_split(all_rows, args.val_ratio, args.seed)
    train_augment = not args.no_augment
    train_ds = UnifiedSymbolDataset(train_rows, image_size=args.image_size, augment=train_augment)
    val_ds = UnifiedSymbolDataset(val_rows, image_size=args.image_size, augment=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SymbolCNN(num_classes=len(class_names)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    if args.no_class_weights:
        crit = nn.CrossEntropyLoss()
        class_weights: torch.Tensor | None = None
    else:
        boosts = parse_boosts(args.boost)
        # Без --boost получаются «честные» веса: только inverse-frequency.
        class_weights = build_class_weights(
            train_rows,
            len(class_names),
            class_names,
            boosts,
        )
        crit = nn.CrossEntropyLoss(weight=class_weights.to(device))
        tag = "честные веса (без предпочтений)" if not boosts else f"boosts={boosts}"
        print(
            f"Веса классов ({tag}):",
            {class_names[i]: round(class_weights[i].item(), 3) for i in range(len(class_names))},
        )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
        train_loss = loss_sum / max(n, 1)

        model.eval()
        correct = 0
        tot = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x).argmax(dim=1)
                correct += (pred == y).sum().item()
                tot += y.size(0)
        acc = correct / max(tot, 1)
        print(f"epoch {epoch:03d}  train_loss={train_loss:.4f}  val_acc={acc:.4f}")
        if acc >= best_acc:
            best_acc = acc
            ckpt = {
                "model": model.state_dict(),
                "class_names": class_names,
                "image_size": args.image_size,
            }
            torch.save(ckpt, args.out_dir / "symbol_cnn.pt")

    meta = {
        "class_names": class_names,
        "num_train": len(train_ds),
        "num_val": len(val_ds),
        "best_val_acc": best_acc,
        "image_size": args.image_size,
        "dataset_mode": args.dataset,
        "class_weights": not args.no_class_weights,
        "boosts": parse_boosts(args.boost),
        "train_augment": train_augment,
    }
    if class_weights is not None:
        meta["class_weight_values"] = [round(class_weights[i].item(), 4) for i in range(len(class_names))]
    (args.out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Сохранено: {args.out_dir / 'symbol_cnn.pt'}  лучшая val_acc={best_acc:.4f}")


if __name__ == "__main__":
    main()

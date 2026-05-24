"""Единый словарь меток: dataset_2 и dataset_3 приводим к именам как в dataset_1."""

import re
from pathlib import Path

# Имена во втором датасете (plus, minus, …) приводим к именам папок первого.
DATASET2_TO_CANONICAL = {
    "plus": "add",
    "minus": "sub",
    "slash": "div",
    "dot": "dec",
}


def parse_dataset2_stem(stem: str) -> str:
    """
    Из имени файла без расширения вида «symbol-0123» извлекает сырую метку symbol.
    """
    m = re.match(r"(.+)-(\d+)$", stem)
    if not m:
        raise ValueError(f"Неожиданное имя файла dataset_2: {stem}")
    return m.group(1)


def raw_label_to_canonical(raw: str) -> str:
    return DATASET2_TO_CANONICAL.get(raw, raw)


# Имена папок в dataset_3 → те же канонические имена, что в dataset_1 (и в объединённой модели).
# Не перечисленные папки остаются как есть (sin, alpha, …).
DATASET3_FOLDER_TO_CANONICAL = {
    "+": "add",
    "-": "sub",
    "=": "eq",
    "times": "mul",
    "div": "div",
    "forward_slash": "div",
    ",": "dec",
    "X": "x",
}


def dataset3_folder_to_canonical(folder_name: str) -> str:
    return DATASET3_FOLDER_TO_CANONICAL.get(folder_name, folder_name)


def discover_classes(
    dataset_1_root: Path,
    dataset_2_root: Path,
    dataset_3_root: Path | None = None,
) -> list[str]:
    """Объединение классов из источников: папки dataset_1/3, имена файлов dataset_2."""
    names: set[str] = set()
    if dataset_1_root.is_dir():
        for p in dataset_1_root.iterdir():
            if p.is_dir() and not p.name.startswith("."):
                names.add(p.name)
    if dataset_2_root.is_dir():
        for p in dataset_2_root.iterdir():
            if p.is_dir() and not p.name.startswith("."):
                names.add(raw_label_to_canonical(p.name))
            elif p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                raw = parse_dataset2_stem(p.stem)
                names.add(raw_label_to_canonical(raw))
    if dataset_3_root and dataset_3_root.is_dir():
        for p in dataset_3_root.iterdir():
            if p.is_dir() and not p.name.startswith("."):
                names.add(dataset3_folder_to_canonical(p.name))
    return sorted(names, key=lambda s: (len(s) > 1, s))


def label_index_map(class_names: list[str]) -> dict[str, int]:
    return {c: i for i, c in enumerate(class_names)}

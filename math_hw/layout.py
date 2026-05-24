"""Порядок символов в строке: степень, LaTeX, plain-текст."""

from __future__ import annotations

from math_hw.display import CLASS_TO_LATEX, label_to_symbol


def _median_height(heights: list[int]) -> float:
    if not heights:
        return 32.0
    s = sorted(heights)
    return float(s[len(s) // 2])


# Операторы на строке — низкие, но не степень.
_BASELINE_OPERATORS = frozenset({"eq", "add", "sub", "mul", "div"})


def mark_superscript_indices(
    boxes: list[tuple[int, int, int, int]],
    labels: list[str] | None = None,
) -> list[bool]:
    """
    boxes: (x, y, w, h) слева направо.
    Степень — символ заметно ВЫШЕ строки (по верхнему краю), не просто низкий «=» или «+».
    """
    n = len(boxes)
    if n == 0:
        return []
    heights = [b[3] for b in boxes]
    med_h = _median_height(heights)

    base_candidates = [
        i
        for i, b in enumerate(boxes)
        if b[3] >= 0.45 * med_h
    ]
    if not base_candidates:
        baseline_top = sum(b[1] for b in boxes) / n
    else:
        baseline_top = sum(boxes[i][1] for i in base_candidates) / len(base_candidates)

    flags = [False] * n
    for i, b in enumerate(boxes):
        if labels and labels[i] in _BASELINE_OPERATORS:
            continue
        top = b[1]
        # Верхний край заметно выше строки; «=» на одной линии с «x» даёт тот же top.
        if top < baseline_top - 0.18 * med_h and b[3] <= 0.85 * med_h:
            flags[i] = True
    return flags


def labels_to_plain_with_scripts(
    labels: list[str],
    is_superscript: list[bool],
) -> str:
    parts: list[str] = []
    i = 0
    while i < len(labels):
        sym = label_to_symbol(labels[i])
        if i + 1 < len(labels) and is_superscript[i + 1]:
            sup = label_to_symbol(labels[i + 1])
            parts.append(f"{sym}^{sup}")
            i += 2
            continue
        if is_superscript[i]:
            parts.append(f"^{sym}")
            i += 1
            continue
        parts.append(sym)
        i += 1
    return "".join(parts)


def labels_to_latex_with_scripts(
    labels: list[str],
    is_superscript: list[bool],
) -> str:
    parts: list[str] = []
    i = 0
    while i < len(labels):
        body = CLASS_TO_LATEX.get(labels[i], labels[i])
        if i + 1 < len(labels) and is_superscript[i + 1]:
            sup = CLASS_TO_LATEX.get(labels[i + 1], labels[i + 1])
            parts.append(f"{body}^{{{sup}}}")
            i += 2
            continue
        if is_superscript[i]:
            parts.append(f"^{{{body}}}")
            i += 1
            continue
        parts.append(body)
        i += 1
    return "".join(parts)

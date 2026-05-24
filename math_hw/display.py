"""Отображение имён классов модели как символов и как фрагмента LaTeX."""

from __future__ import annotations

# Внутренние имена классов (как в датасете) → символ для текста/рамок
CLASS_TO_SYMBOL = {
    "add": "+",
    "sub": "-",
    "mul": "×",
    "div": "÷",
    "eq": "=",
    "dec": ".",
}

# То же для LaTeX (тело выражения в math mode)
CLASS_TO_LATEX = {
    "add": "+",
    "sub": "-",
    "mul": r"\times",
    "div": r"\div",
    "eq": "=",
    "dec": ".",
}


def label_to_symbol(name: str) -> str:
    """Для вывода пользователю вместо add, sub, …"""
    return CLASS_TO_SYMBOL.get(name, name)


# Для cv2.putText (без Unicode × ÷)
CLASS_TO_ASCII = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "eq": "=",
    "dec": ".",
}


def label_to_ascii_symbol(name: str) -> str:
    return CLASS_TO_ASCII.get(name, name)


def labels_to_latex_expression(labels: list[str]) -> str:
    """Склеивает распознанные классы в одну строку для st.latex / KaTeX."""
    return "".join(CLASS_TO_LATEX.get(x, x) for x in labels)

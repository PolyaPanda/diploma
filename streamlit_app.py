#!/usr/bin/env python3
"""Веб-интерфейс: загрузка изображения, сегментация и распознавание символов."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from math_hw.display import label_to_symbol
from math_hw.layout import labels_to_latex_with_scripts, labels_to_plain_with_scripts
from math_hw.inference import load_model, recognize_from_bgr

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CKPT = PROJECT_ROOT / "checkpoints" / "symbol_cnn.pt"


@st.cache_resource
def cached_model(ckpt_path_str: str):
    ckpt_path = Path(ckpt_path_str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names, image_size = load_model(ckpt_path, device)
    return model, class_names, image_size, device


def main():
    st.set_page_config(page_title="Рукописные математические символы", layout="wide")
    st.markdown(
        """
<style>
    div[data-testid="stLatex"] .katex { font-size: 2.75rem !important; }
    div[data-testid="stLatex"] .katex-display { margin: 1rem 0; }
    .stCodeBlock pre, .stCodeBlock code { font-size: 1.35rem !important; line-height: 1.45 !important; }
    div[data-testid="stDataFrame"] { font-size: 1.2rem !important; }
    .stAlert { font-size: 1.25rem !important; }
    h3 { font-size: 1.6rem !important; }
    section[data-testid="stSidebar"] { font-size: 1.1rem; }
    section[data-testid="stSidebar"] .stMarkdown p { font-size: 1.1rem; }
</style>
""",
        unsafe_allow_html=True,
    )
    st.title("Сегментация и распознавание рукописных символов")
    st.markdown(
        '<p style="font-size:1.2rem;">Загрузите изображение с формулой или строкой символов '
        "(тёмные или цветные штрихи на светлом фоне — маркер, ручка, скан).</p>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Параметры")
        min_area = st.slider("Мин. площадь контура (min_area)", 20, 500, 80, help="Уменьшите, если мелкие символы не находятся.")
        ckpt = st.text_input("Путь к чекпоинту", value=str(DEFAULT_CKPT))
        if not Path(ckpt).is_file():
            st.warning("Файл модели не найден. Выполните обучение: `python train.py`")
        st.divider()
        st.markdown("**Запуск из терминала:** `streamlit run streamlit_app.py`")

    uploaded = st.file_uploader("Изображение", type=["png", "jpg", "jpeg", "webp", "bmp"])

    if uploaded is None:
        st.info("Выберите файл изображения.")
        return

    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        st.error("Не удалось прочитать изображение.")
        return

    if not Path(ckpt).is_file():
        st.error("Сначала обучите модель и укажите корректный путь к чекпоинту в боковой панели.")
        return

    model, class_names, image_size, device = cached_model(str(Path(ckpt).resolve()))
    preds, vis_bgr, preprocessed_bgr = recognize_from_bgr(
        bgr, model, device, class_names, image_size, min_area=min_area
    )
    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    prep_rgb = cv2.cvtColor(preprocessed_bgr, cv2.COLOR_BGR2RGB)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### Исходник")
        st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with col2:
        st.markdown("### После предобработки")
        st.image(prep_rgb, use_container_width=True)
    with col3:
        st.markdown("### Сегментация и метки")
        st.image(vis_rgb, use_container_width=True)

    if not preds:
        st.warning("Символы не найдены. Попробуйте изменить min_area или другое изображение.")
        return

    labels = [p.label for p in preds]
    script_flags = [p.is_superscript for p in preds]
    sequence_plain = labels_to_plain_with_scripts(labels, script_flags)
    st.success(f"**Выражение (символы):** `{sequence_plain}`")

    latex_body = labels_to_latex_with_scripts(labels, script_flags)
    st.markdown('<p style="font-size:1.35rem;font-weight:600;">LaTeX (рендер)</p>', unsafe_allow_html=True)
    st.latex(latex_body)

    st.markdown(
        '<p style="font-size:1.25rem;"><strong>Строка LaTeX</strong> — для копирования; при необходимости оберните в '
        r"<code>$…$</code> или <code>\[…\]</code>.</p>",
        unsafe_allow_html=True,
    )
    st.code(latex_body, language=None)

    rows = [
        {
            "№": i + 1,
            "Символ": label_to_symbol(p.label),
            "Степень": "да" if p.is_superscript else "",
            "Уверенность": f"{p.confidence:.3f}",
            "x,y": f"{p.x},{p.y}",
            "w×h": f"{p.w}×{p.h}",
        }
        for i, p in enumerate(preds)
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

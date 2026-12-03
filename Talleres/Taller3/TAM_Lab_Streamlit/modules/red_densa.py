"""Módulo interactivo para la pestaña RED DENSA de TAM Lab."""

from __future__ import annotations

import streamlit as st

from modules._clasificacion_ui import (
    COLOR_PRIMARIO,
    obtener_artefactos_clasificacion,
    obtener_modelo_denso,
    render_introduccion_clasificador,
    render_resultados_entrenamiento,
    render_selector_e_inferencia,
)
from src.clasificacion import obtener_resumen_parametros


def render() -> None:
    """Renderiza la pestaña interactiva RED DENSA."""
    try:
        modelo = obtener_modelo_denso()
        config, historial_denso, _, df_metricas = obtener_artefactos_clasificacion()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"No fue posible inicializar el módulo de Red Densa: {exc}")
        return

    resumen_params = obtener_resumen_parametros(modelo)

    render_introduccion_clasificador(
        titulo="Red Neuronal Densa (Perceptrón Multicapa)",
        descripcion=(
            "Clasifica dígitos manuscritos del 0 al 9 mediante una red neuronal totalmente "
            "conectada entrenada sobre el conjunto de datos MNIST. Su objetivo es explorar "
            "cómo cada imagen de 28 × 28 píxeles se transforma en un vector plano de 784 "
            "valores para estimar la probabilidad de cada dígito."
        ),
        arquitectura_texto=(
            "Arquitectura: entrada de 784 píxeles aplanados → dos capas ocultas de 64 neuronas "
            "(activación ReLU) → capa de salida de 10 neuronas (activación Softmax)."
        ),
        resumen_params=resumen_params,
    )

    render_selector_e_inferencia(
        modelo=modelo,
        config=config,
        arquitectura="densa",
        prefijo_clave="rd_",
        color_grafica=COLOR_PRIMARIO,
    )

    render_resultados_entrenamiento(
        historial=historial_denso,
        df_metricas=df_metricas,
        identificador_modelo="Red Densa",
        nombre_legible="Red Densa (DNN)",
        resumen_params=resumen_params,
    )

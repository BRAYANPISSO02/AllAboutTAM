"""Punto de entrada principal de TAM Lab — Laboratorio Interactivo de Aprendizaje de Máquina.

Aplicación educativa modular en Streamlit para la asignatura Teoría de Aprendizaje
de Máquina (TAM 2026). En esta primera etapa se implementa únicamente la estructura
base de navegación y documentación interactiva sin cargar modelos ni ejecutar
entrenamientos.
"""

from __future__ import annotations

import streamlit as st

from modules import (
    agentes_chatbot,
    red_convolucional,
    red_densa,
    regresion,
    series_temporales,
)


def configurar_pagina() -> None:
    """Configura el diseño general y los estilos sobrios de la aplicación."""
    st.set_page_config(
        page_title="TAM Lab — Laboratorio Interactivo de Aprendizaje de Máquina",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2.5rem;
                max-width: 1280px;
            }
            .tam-encabezado {
                border-left: 4px solid #1E3A5F;
                padding: 0.25rem 0 0.25rem 1rem;
                margin-bottom: 1.5rem;
            }
            .tam-encabezado h1 {
                margin: 0;
                font-size: 1.95rem;
                font-weight: 700;
                color: #1E3A5F;
                line-height: 1.25;
            }
            .tam-encabezado p {
                margin: 0.35rem 0 0 0;
                font-size: 1rem;
                color: #4B5563;
            }
            .stTabs [data-baseweb="tab-list"] {
                gap: 0.5rem;
                border-bottom: 1px solid #D1D5DB;
            }
            .stTabs [data-baseweb="tab"] {
                padding: 0.65rem 1.1rem;
                font-weight: 600;
                color: #374151;
            }
            .stTabs [aria-selected="true"] {
                color: #1E3A5F;
            }
            .tam-pie {
                margin-top: 2.5rem;
                padding-top: 1rem;
                border-top: 1px solid #E5E7EB;
                color: #6B7280;
                font-size: 0.875rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_encabezado() -> None:
    """Renderiza el encabezado institucional de TAM Lab."""
    st.markdown(
        """
        <div class="tam-encabezado">
            <h1>TAM Lab — Laboratorio Interactivo de Aprendizaje de Máquina</h1>
            <p>
                Entorno educativo modular de la asignatura Teoría de Aprendizaje de Máquina
                (TAM 2026) para explorar modelos de clasificación, regresión y predicción de
                series temporales.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pie() -> None:
    """Renderiza un pie de página discreto con el estado actual de la etapa."""
    st.markdown(
        """
        <div class="tam-pie">
            TAM Lab · Teoría de Aprendizaje de Máquina (2026) · Etapa 1: arquitectura base e interfaz modular.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Ejecuta la aplicación principal con las cinco pestañas horizontales."""
    configurar_pagina()
    render_encabezado()

    (
        tab_red_densa,
        tab_red_convolucional,
        tab_regresion,
        tab_series,
        tab_agentes,
    ) = st.tabs(
        [
            "RED DENSA",
            "RED CONVOLUCIONAL",
            "REGRESION",
            "SERIES TEMPORALES",
            "Agente IA – RETIE",
        ]
    )

    with tab_red_densa:
        red_densa.render()

    with tab_red_convolucional:
        red_convolucional.render()

    with tab_regresion:
        regresion.render()

    with tab_series:
        series_temporales.render()

    with tab_agentes:
        agentes_chatbot.render()

    render_pie()


if __name__ == "__main__":
    main()

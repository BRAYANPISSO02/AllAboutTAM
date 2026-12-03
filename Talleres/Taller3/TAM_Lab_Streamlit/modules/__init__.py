"""Módulos de interfaz gráfica de TAM Lab y componentes reutilizables."""

from __future__ import annotations

import streamlit as st

from src.utils import ModuloAcademico, listar_artefactos_disponibles


def render_modulo_academico(modulo: ModuloAcademico) -> None:
    """Renderiza la vista estructurada base de un módulo académico de TAM Lab.

    Presenta título, descripción académica, objetivo, enfoque metodológico y
    funcionalidades previstas sin exponer código ni resultados ficticios.
    """
    st.subheader(modulo.titulo)
    st.caption(f"Cuaderno de referencia: {modulo.cuaderno_origen}")

    col_principal, col_lateral = st.columns([1.35, 1.0], gap="large")

    with col_principal:
        with st.container(border=True):
            st.markdown("#### Descripción académica")
            st.write(modulo.descripcion)

            st.markdown("#### Objetivo del módulo")
            st.write(modulo.objetivo)

        with st.container(border=True):
            st.markdown("#### Base metodológica del cuaderno")
            for punto in modulo.enfoque_metodologico:
                st.markdown(f"- {punto}")

    with col_lateral:
        with st.container(border=True):
            st.markdown("#### Funcionalidades que se implementarán")
            for funcionalidad in modulo.funcionalidades_pendientes:
                st.markdown(f"- {funcionalidad}")

        artefactos = listar_artefactos_disponibles(modulo.subcarpeta_modelos)
        if artefactos:
            estado = (
                f"Se detectaron {len(artefactos)} artefacto(s) en la carpeta de modelos. "
                "La carga e inferencia se habilitarán en la siguiente etapa."
            )
        else:
            estado = (
                "Etapa inicial de estructura: los modelos preentrenados y la inferencia "
                "interactiva se integrarán en las próximas etapas."
            )
        st.info(estado)

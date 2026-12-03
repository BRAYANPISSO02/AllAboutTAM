"""Módulo interactivo para la pestaña RED CONVOLUCIONAL de TAM Lab."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from modules._clasificacion_ui import (
    COLOR_CNN,
    grafica_comparativa_exactitud_barras,
    grafica_comparativa_validacion,
    obtener_artefactos_clasificacion,
    obtener_modelo_convolucional,
    obtener_modelo_denso,
    render_introduccion_clasificador,
    render_resultados_entrenamiento,
    render_selector_e_inferencia,
)
from src.clasificacion import (
    ResultadoPrediccion,
    ResultadoPreprocesamiento,
    obtener_metricas_modelo,
    obtener_resumen_parametros,
    predecir_digito,
)


def _render_comparacion_misma_imagen(
    prep: ResultadoPreprocesamiento,
    pred_cnn: ResultadoPrediccion,
    etiqueta_real: int | None,
) -> None:
    """Permite contrastar DNN y CNN sobre exactamente la misma imagen preprocesada."""
    comparar = st.checkbox(
        "Comparar la predicción con la Red Densa (DNN) sobre esta misma imagen",
        value=False,
        key="rc_comparar_misma_imagen",
    )
    if not comparar:
        return

    try:
        modelo_denso = obtener_modelo_denso()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"No fue posible cargar la Red Densa para comparar: {exc}")
        return

    # Se usa exactamente la misma imagen preprocesada adaptando únicamente la forma
    pred_dnn = predecir_digito(modelo_denso, prep.tensor_denso)

    with st.container(border=True):
        st.markdown("**Comparación sobre la misma imagen preprocesada (DNN vs. CNN)**")
        c_dnn, c_cnn = st.columns(2, gap="medium")

        with c_dnn:
            st.markdown("##### Red Neuronal Densa (DNN)")
            st.caption("Forma de entrada: vector plano de 784 valores")
            d1, d2 = st.columns(2)
            d1.metric("Dígito predicho", str(pred_dnn.digito_predicho))
            d2.metric("Probabilidad", f"{pred_dnn.probabilidad_maxima * 100:.2f} %")
            if etiqueta_real is not None:
                if pred_dnn.digito_predicho == etiqueta_real:
                    st.success(f"Acierto (etiqueta real: {etiqueta_real}).")
                else:
                    st.error(f"Error (etiqueta real: {etiqueta_real}).")

        with c_cnn:
            st.markdown("##### Red Neuronal Convolucional (CNN)")
            st.caption("Forma de entrada: imagen 28 × 28 × 1")
            r1, r2 = st.columns(2)
            r1.metric("Dígito predicho", str(pred_cnn.digito_predicho))
            r2.metric("Probabilidad", f"{pred_cnn.probabilidad_maxima * 100:.2f} %")
            if etiqueta_real is not None:
                if pred_cnn.digito_predicho == etiqueta_real:
                    st.success(f"Acierto (etiqueta real: {etiqueta_real}).")
                else:
                    st.error(f"Error (etiqueta real: {etiqueta_real}).")

        if pred_dnn.digito_predicho == pred_cnn.digito_predicho:
            st.info(
                f"Ambas arquitecturas coinciden en predecir el dígito **{pred_cnn.digito_predicho}** "
                "para esta muestra."
            )
        else:
            st.warning(
                f"Las arquitecturas difieren en esta imagen: la DNN predice "
                f"**{pred_dnn.digito_predicho}** y la CNN predice **{pred_cnn.digito_predicho}**."
            )


def _render_comparacion_arquitecturas(
    hist_dense: dict[str, list[float]],
    hist_conv: dict[str, list[float]],
    df_metricas: pd.DataFrame,
    params_cnn: dict[str, int],
    config: dict[str, Any],
) -> None:
    """Sección desplegable de comparación académica entre DNN y CNN."""
    with st.expander("Comparación entre arquitecturas DNN y CNN", expanded=False):
        m_dnn = obtener_metricas_modelo(df_metricas, "Red Densa")
        m_cnn = obtener_metricas_modelo(df_metricas, "Red Convolucional")

        if m_dnn is None or m_cnn is None:
            st.warning(
                "No se encontraron las métricas completas de ambas arquitecturas en el archivo CSV."
            )
            return

        params_dnn_total = int(
            config.get("modelos", {}).get("red_densa", {}).get("num_parametros", 0)
        )
        if params_dnn_total <= 0:
            try:
                params_dnn_total = obtener_resumen_parametros(obtener_modelo_denso())["totales"]
            except Exception:  # noqa: BLE001
                params_dnn_total = 0

        acc_dnn_tr = float(m_dnn["Accuracy (Entrenamiento)"])
        acc_dnn_te = float(m_dnn["Accuracy (Prueba)"])
        loss_dnn_tr = float(m_dnn["Loss (Entrenamiento)"])
        loss_dnn_te = float(m_dnn["Loss (Prueba)"])

        acc_cnn_tr = float(m_cnn["Accuracy (Entrenamiento)"])
        acc_cnn_te = float(m_cnn["Accuracy (Prueba)"])
        loss_cnn_tr = float(m_cnn["Loss (Entrenamiento)"])
        loss_cnn_te = float(m_cnn["Loss (Prueba)"])

        tabla_comp = pd.DataFrame(
            [
                {
                    "Arquitectura": "Red Densa (DNN)",
                    "Parámetros": f"{params_dnn_total:,}".replace(",", " "),
                    "Exactitud Entrenamiento": f"{acc_dnn_tr * 100:.2f} %",
                    "Exactitud Prueba": f"{acc_dnn_te * 100:.2f} %",
                    "Pérdida Entrenamiento": f"{loss_dnn_tr:.4f}",
                    "Pérdida Prueba": f"{loss_dnn_te:.4f}",
                },
                {
                    "Arquitectura": "Red Convolucional (CNN)",
                    "Parámetros": f"{params_cnn['totales']:,}".replace(",", " "),
                    "Exactitud Entrenamiento": f"{acc_cnn_tr * 100:.2f} %",
                    "Exactitud Prueba": f"{acc_cnn_te * 100:.2f} %",
                    "Pérdida Entrenamiento": f"{loss_cnn_tr:.4f}",
                    "Pérdida Prueba": f"{loss_cnn_te:.4f}",
                },
            ]
        )

        st.dataframe(tabla_comp, hide_index=True, width="stretch")

        col_barras, col_val = st.columns(2, gap="large")
        with col_barras:
            st.altair_chart(
                grafica_comparativa_exactitud_barras(
                    acc_dnn_train=acc_dnn_tr,
                    acc_dnn_test=acc_dnn_te,
                    acc_cnn_train=acc_cnn_tr,
                    acc_cnn_test=acc_cnn_te,
                ),
                width="stretch",
            )
        with col_val:
            graf_val = grafica_comparativa_validacion(hist_dense, hist_conv)
            if graf_val is not None:
                st.altair_chart(graf_val, width="stretch")

        st.markdown("##### Vectorización directa frente a conservación de la estructura espacial")
        st.write(
            "La **Red Neuronal Densa (DNN)** aplana la imagen en un vector unidimensional de "
            "784 entradas, por lo que trata cada píxel de manera independiente sin aprovechar "
            "explícitamente la vecindad geométrica entre píxeles contiguos. En cambio, la "
            "**Red Neuronal Convolucional (CNN)** mantiene la matriz bidimensional de 28 × 28 × 1 "
            "y aplica filtros compartidos que capturan bordes, curvaturas y patrones locales "
            "con menor sensibilidad a pequeños desplazamientos y menos parámetros totales en este experimento."
        )
        st.caption(
            "Nota metodológica: aunque en MNIST la CNN alcanza mayor exactitud de prueba con "
            "menos parámetros, ninguna arquitectura es universalmente superior; la elección "
            "adecuada depende de si los datos poseen estructura espacial local, del tamaño del "
            "conjunto de datos y de las restricciones computacionales de cada problema."
        )


def render() -> None:
    """Renderiza la pestaña interactiva RED CONVOLUCIONAL."""
    try:
        modelo_cnn = obtener_modelo_convolucional()
        config, hist_dense, hist_conv, df_metricas = obtener_artefactos_clasificacion()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"No fue posible inicializar el módulo de Red Convolucional: {exc}")
        return

    resumen_params_cnn = obtener_resumen_parametros(modelo_cnn)

    render_introduccion_clasificador(
        titulo="Red Neuronal Convolucional (CNN)",
        descripcion=(
            "Clasifica dígitos manuscritos del 0 al 9 conservando la estructura espacial "
            "bidimensional de las imágenes MNIST (28 × 28 × 1). Su objetivo es mostrar cómo "
            "las capas convolucionales y de agrupamiento máximo extraen rasgos visuales "
            "locales y jerárquicos para reconocer cada dígito."
        ),
        arquitectura_texto=(
            "Arquitectura real: entrada (28 × 28 × 1) → Conv2D (32 filtros 3×3, padding same, ReLU) "
            "→ MaxPooling2D (2×2) → Conv2D (64 filtros 3×3, padding same, ReLU) → MaxPooling2D (2×2) "
            "→ Flatten → capa densa de salida de 10 neuronas (Softmax)."
        ),
        resumen_params=resumen_params_cnn,
    )

    prep_activa, pred_activa, etiqueta_real = render_selector_e_inferencia(
        modelo=modelo_cnn,
        config=config,
        arquitectura="convolucional",
        prefijo_clave="rc_",
        color_grafica=COLOR_CNN,
    )

    if prep_activa is not None and pred_activa is not None:
        _render_comparacion_misma_imagen(
            prep=prep_activa,
            pred_cnn=pred_activa,
            etiqueta_real=etiqueta_real,
        )

    render_resultados_entrenamiento(
        historial=hist_conv,
        df_metricas=df_metricas,
        identificador_modelo="Red Convolucional",
        nombre_legible="Red Convolucional (CNN)",
        resumen_params=resumen_params_cnn,
    )

    _render_comparacion_arquitecturas(
        hist_dense=hist_dense,
        hist_conv=hist_conv,
        df_metricas=df_metricas,
        params_cnn=resumen_params_cnn,
        config=config,
    )

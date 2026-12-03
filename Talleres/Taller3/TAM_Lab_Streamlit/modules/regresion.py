"""Módulo interactivo para la pestaña REGRESION de TAM Lab."""

from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.regresion import (
    TipoExperimentoRegresion,
    calcular_residuos,
    cargar_configuracion_regresion,
    cargar_datos_experimento,
    cargar_historial_regresion,
    cargar_metricas_regresion,
    cargar_modelo_regresion,
    evaluar_funcion_teorica,
    extraer_pesos_modelo_lineal,
    formatear_metadato,
    obtener_config_experimento,
    obtener_fila_metricas_experimento,
    obtener_rango_dominio,
    obtener_resumen_parametros,
    predecir_regresion,
)

COLOR_REAL = "#1E3A5F"
COLOR_PRED = "#D97706"
COLOR_TEST = "#64748B"
COLOR_RESIDUO = "#0F766E"
COLOR_PUNTO = "#DC2626"
MAX_PUNTOS_CURVA = 1200


@st.cache_resource(show_spinner="Cargando modelo de regresión...")
def _obtener_modelo_regresion(tipo_experimento: TipoExperimentoRegresion) -> Any:
    """Carga en caché el modelo Keras preentrenado con `compile=False`."""
    config = cargar_configuracion_regresion()
    return cargar_modelo_regresion(tipo_experimento, config=config)


@st.cache_data
def _obtener_artefactos_regresion(
    tipo_experimento: TipoExperimentoRegresion,
) -> tuple[dict[str, Any], dict[str, list[float]], pd.DataFrame, dict[str, np.ndarray]]:
    """Carga en caché configuración, historial, métricas CSV y datos NPZ."""
    config = cargar_configuracion_regresion()
    historial = cargar_historial_regresion(tipo_experimento, config=config)
    df_metricas = cargar_metricas_regresion()
    datos_npz = cargar_datos_experimento(tipo_experimento, config=config)
    return config, historial, df_metricas, datos_npz


def _ordenar_y_filtrar_curva(
    x_arr: np.ndarray,
    y_real: np.ndarray,
    y_pred: np.ndarray,
    x_min: float,
    x_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ordena por `x`, filtra al subintervalo visible y limita densidad para Altair."""
    x_1d = np.asarray(x_arr, dtype=np.float64).reshape(-1)
    yr_1d = np.asarray(y_real, dtype=np.float64).reshape(-1)
    yp_1d = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    orden = np.argsort(x_1d)
    x_ord, yr_ord, yp_ord = x_1d[orden], yr_1d[orden], yp_1d[orden]

    mascara = (x_ord >= x_min) & (x_ord <= x_max)
    x_vis, yr_vis, yp_vis = x_ord[mascara], yr_ord[mascara], yp_ord[mascara]

    if len(x_vis) > MAX_PUNTOS_CURVA:
        paso = max(1, len(x_vis) // MAX_PUNTOS_CURVA)
        indices = np.arange(0, len(x_vis), paso)
        if indices[-1] != len(x_vis) - 1:
            indices = np.append(indices, len(x_vis) - 1)
        x_vis, yr_vis, yp_vis = x_vis[indices], yr_vis[indices], yp_vis[indices]

    return x_vis, yr_vis, yp_vis


def _grafica_funcion_y_prediccion(
    x_curva: np.ndarray,
    y_real_curva: np.ndarray,
    y_pred_curva: np.ndarray,
    x0: float,
    y_real_x0: float,
    y_pred_x0: float,
    etiqueta_x: str,
    etiqueta_y: str,
    titulo: str,
    x_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
) -> alt.LayerChart:
    """Grafica la curva real, la aproximación neuronal, muestras opcionales y el punto x0."""
    df_curvas = pd.DataFrame(
        {
            "x": np.concatenate([x_curva, x_curva]),
            "y": np.concatenate([y_real_curva, y_pred_curva]),
            "Serie": (["Función original"] * len(x_curva))
            + (["Aproximación neuronal"] * len(x_curva)),
        }
    )

    capas: list[alt.Chart] = []

    if x_test is not None and y_test is not None and len(x_test) > 0:
        df_test = pd.DataFrame({"x": x_test, "y": y_test})
        capas.append(
            alt.Chart(df_test)
            .mark_circle(size=24, opacity=0.35, color=COLOR_TEST)
            .encode(
                x=alt.X("x:Q", title=etiqueta_x),
                y=alt.Y("y:Q", title=etiqueta_y),
                tooltip=[
                    alt.Tooltip("x:Q", title="x (prueba)", format=".4f"),
                    alt.Tooltip("y:Q", title="y real (prueba)", format=".4f"),
                ],
            )
        )

    curvas = (
        alt.Chart(df_curvas)
        .mark_line(strokeWidth=2.3)
        .encode(
            x=alt.X("x:Q", title=etiqueta_x),
            y=alt.Y("y:Q", title=etiqueta_y),
            color=alt.Color(
                "Serie:N",
                title="Curva",
                scale=alt.Scale(
                    domain=["Función original", "Aproximación neuronal"],
                    range=[COLOR_REAL, COLOR_PRED],
                ),
            ),
            strokeDash=alt.StrokeDash(
                "Serie:N",
                scale=alt.Scale(
                    domain=["Función original", "Aproximación neuronal"],
                    range=[[1, 0], [6, 3]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Serie:N", title="Serie"),
                alt.Tooltip("x:Q", title="x", format=".4f"),
                alt.Tooltip("y:Q", title="y", format=".5f"),
            ],
        )
    )
    capas.append(curvas)

    df_punto = pd.DataFrame(
        [
            {"x": x0, "y": y_real_x0, "Tipo": "Valor teórico en x"},
            {"x": x0, "y": y_pred_x0, "Tipo": "Predicción neuronal en x"},
        ]
    )
    puntos_x0 = (
        alt.Chart(df_punto)
        .mark_point(size=95, filled=True, stroke="white", strokeWidth=1.5)
        .encode(
            x=alt.X("x:Q"),
            y=alt.Y("y:Q"),
            color=alt.Color(
                "Tipo:N",
                scale=alt.Scale(
                    domain=["Valor teórico en x", "Predicción neuronal en x"],
                    range=[COLOR_REAL, COLOR_PUNTO],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Tipo:N", title="Punto evaluado"),
                alt.Tooltip("x:Q", title="x", format=".4f"),
                alt.Tooltip("y:Q", title="y", format=".6f"),
            ],
        )
    )
    capas.append(puntos_x0)

    return (
        alt.layer(*capas)
        .properties(title=titulo, height=340)
        .interactive()
        .configure_view(strokeWidth=0)
    )


def _grafica_historial(
    valores: list[float],
    valores_val: list[float] | None,
    titulo: str,
    etiqueta_y: str,
    escala_log: bool = False,
) -> alt.Chart:
    """Construye la gráfica de evolución por época a partir del historial real."""
    registros = [
        {"Época": idx, "Conjunto": "Entrenamiento", "Valor": val}
        for idx, val in enumerate(valores, start=1)
    ]
    if valores_val is not None:
        registros.extend(
            {"Época": idx, "Conjunto": "Validación", "Valor": val}
            for idx, val in enumerate(valores_val, start=1)
        )

    df = pd.DataFrame(registros)
    usar_log = escala_log and bool(df["Valor"].min() > 0)
    escala_y = alt.Scale(type="log") if usar_log else alt.Scale()

    return (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("Época:Q", title="Época"),
            y=alt.Y("Valor:Q", title=etiqueta_y, scale=escala_y),
            color=alt.Color(
                "Conjunto:N",
                scale=alt.Scale(
                    domain=["Entrenamiento", "Validación"],
                    range=[COLOR_REAL, COLOR_PRED],
                ),
            ),
            tooltip=[
                alt.Tooltip("Época:Q", title="Época"),
                alt.Tooltip("Conjunto:N", title="Conjunto"),
                alt.Tooltip("Valor:Q", title=etiqueta_y, format=".6f"),
            ],
        )
        .properties(title=titulo, height=250)
        .configure_view(strokeWidth=0)
    )


def _grafica_real_vs_predicho(y_real: np.ndarray, y_pred: np.ndarray) -> alt.LayerChart:
    """Gráfica de dispersión de valores reales frente a predichos en prueba."""
    yr = np.asarray(y_real, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    vmin = float(min(yr.min(), yp.min()))
    vmax = float(max(yr.max(), yp.max()))

    df_pts = pd.DataFrame({"Real": yr, "Predicho": yp})
    df_diag = pd.DataFrame({"Real": [vmin, vmax], "Predicho": [vmin, vmax]})

    puntos = (
        alt.Chart(df_pts)
        .mark_circle(size=28, opacity=0.55, color=COLOR_REAL)
        .encode(
            x=alt.X("Real:Q", title="Valor real (prueba)"),
            y=alt.Y("Predicho:Q", title="Valor predicho (prueba)"),
            tooltip=[
                alt.Tooltip("Real:Q", title="Real", format=".5f"),
                alt.Tooltip("Predicho:Q", title="Predicho", format=".5f"),
            ],
        )
    )
    diagonal = (
        alt.Chart(df_diag)
        .mark_line(color=COLOR_PRED, strokeDash=[5, 3], strokeWidth=1.8)
        .encode(x="Real:Q", y="Predicho:Q")
    )

    return (
        alt.layer(puntos, diagonal)
        .properties(title="Valores reales frente a predichos (prueba)", height=265)
        .configure_view(strokeWidth=0)
    )


def _grafica_residuos(
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
    etiqueta_x: str,
) -> alt.LayerChart:
    """Gráfica ordenada de residuos `y_real - y_pred` sobre el conjunto de prueba."""
    x_1d = np.asarray(x_test, dtype=np.float64).reshape(-1)
    res_1d = calcular_residuos(y_test, y_pred_test)
    orden = np.argsort(x_1d)
    df_res = pd.DataFrame({"x": x_1d[orden], "Residuo": res_1d[orden]})

    puntos = (
        alt.Chart(df_res)
        .mark_circle(size=28, opacity=0.6, color=COLOR_RESIDUO)
        .encode(
            x=alt.X("x:Q", title=etiqueta_x),
            y=alt.Y("Residuo:Q", title="Residuo (y real − y predicho)"),
            tooltip=[
                alt.Tooltip("x:Q", title="x", format=".4f"),
                alt.Tooltip("Residuo:Q", title="Residuo", format=".6f"),
            ],
        )
    )
    linea_cero = (
        alt.Chart(pd.DataFrame({"y": [0.0]}))
        .mark_rule(color="#6B7280", strokeDash=[4, 4])
        .encode(y="y:Q")
    )

    return (
        alt.layer(puntos, linea_cero)
        .properties(title="Residuos sobre el conjunto de prueba", height=250)
        .configure_view(strokeWidth=0)
    )


def _render_encabezado_experimento(
    tipo_exp: TipoExperimentoRegresion,
    exp_cfg: dict[str, Any],
    resumen_params: dict[str, int],
    modelo: Any,
) -> None:
    """Renderiza descripción académica, características reales y parámetros del experimento."""
    params_fn = exp_cfg["parametros_funcion_real"]
    hiper = exp_cfg["hiperparametros"]
    epocas = hiper.get("epochs")

    col_desc, col_stats = st.columns([2.1, 1.05], gap="large")

    if tipo_exp == "lineal":
        m_real = float(params_fn["m"])
        b_real = float(params_fn["b"])
        pesos_modelo = extraer_pesos_modelo_lineal(modelo)
        m_est = pesos_modelo["m_estimado"]
        b_est = pesos_modelo["b_estimado"]

        with col_desc:
            st.markdown("#### A. Regresión lineal mediante una neurona")
            st.write(
                "Aproxima una relación lineal determinista utilizando la arquitectura neuronal "
                "más simple posible: una entrada escalar conectada a una única neurona con "
                "activación lineal. Permite comprobar cómo el descenso de gradiente ajusta "
                "directamente la pendiente y el intercepto de la recta."
            )
            st.caption(
                f"Función objetivo: y = {m_real:g}x + {b_real:g} · "
                f"Arquitectura: entrada escalar (1) → capa densa de 1 neurona (activación lineal) · "
                f"Muestras totales: {formatear_metadato(params_fn.get('num_muestras_total'))} "
                f"({formatear_metadato(params_fn.get('num_train'))} entrenamiento / "
                f"{formatear_metadato(params_fn.get('num_test'))} prueba)."
            )

            tabla_pesos = pd.DataFrame(
                [
                    {
                        "Parámetro": "Pendiente (m)",
                        "Valor real": f"{m_real:.6f}",
                        "Valor aprendido": f"{m_est:.6f}",
                        "Error absoluto": f"{abs(m_real - m_est):.6f}",
                    },
                    {
                        "Parámetro": "Intercepto (b)",
                        "Valor real": f"{b_real:.6f}",
                        "Valor aprendido": f"{b_est:.6f}",
                        "Error absoluto": f"{abs(b_real - b_est):.6f}",
                    },
                ]
            )
            st.dataframe(tabla_pesos, hide_index=True, width="stretch")

        with col_stats:
            with st.container(border=True):
                st.metric(
                    "Parámetros entrenables",
                    formatear_metadato(resumen_params["entrenables"]),
                )
                st.caption(
                    f"Totales: {formatear_metadato(resumen_params['totales'])} · "
                    f"Épocas: {formatear_metadato(epocas)}"
                )
                st.caption(
                    f"Optimizador: {formatear_metadato(hiper.get('optimizador'))} · "
                    f"Pérdida: {formatear_metadato(hiper.get('loss'))}"
                )
    else:
        f_hz = params_fn.get("f_hz")
        fs_hz = params_fn.get("fs_hz")
        periodo_s = params_fn.get("periodo_s")
        muestras_periodo = params_fn.get("muestras_por_periodo")
        capas_cfg = exp_cfg.get("arquitectura", [])
        ocultas = [
            f"{c['units']} ({c['activation'].upper()})"
            for c in capas_cfg
            if c.get("capa") == "Dense" and c.get("units", 0) > 1
        ]
        resumen_arq = (
            "entrada escalar → " + " → ".join(ocultas) + " → salida lineal (1)"
            if ocultas
            else "entrada escalar → capas densas SELU → salida lineal"
        )

        with col_desc:
            st.markdown("#### B. Regresión no lineal de una señal cosenoidal")
            st.write(
                "Aproxima una señal periódica no lineal mediante una red neuronal profunda "
                "compuesta exclusivamente por capas densas con activaciones no lineales SELU. "
                "Muestra cómo una red multicapa puede reconstruir oscilaciones continuas "
                "dentro del intervalo de entrenamiento sin emplear convoluciones."
            )
            st.caption(
                f"Función objetivo: y = cos(2πfx) · Arquitectura: {resumen_arq}."
            )

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Frecuencia", formatear_metadato(f_hz, " Hz", decimales=0))
            s2.metric("Muestreo", formatear_metadato(fs_hz, " Hz", decimales=0))
            s3.metric("Período", formatear_metadato(periodo_s, " s", decimales=2))
            s4.metric(
                "Muestras / período",
                formatear_metadato(
                    int(round(muestras_periodo)) if muestras_periodo is not None else None
                ),
            )

        with col_stats:
            with st.container(border=True):
                st.metric(
                    "Parámetros entrenables",
                    formatear_metadato(resumen_params["entrenables"]),
                )
                st.caption(
                    f"Totales: {formatear_metadato(resumen_params['totales'])} · "
                    f"Épocas: {formatear_metadato(epocas)}"
                )
                st.caption(
                    f"Muestras totales: {formatear_metadato(params_fn.get('num_muestras_total'))} "
                    f"({formatear_metadato(params_fn.get('num_train'))} entren. / "
                    f"{formatear_metadato(params_fn.get('num_test'))} prueba)"
                )


def _render_resultados_evaluacion(
    tipo_exp: TipoExperimentoRegresion,
    exp_cfg: dict[str, Any],
    historial: dict[str, list[float]],
    df_metricas: pd.DataFrame,
    datos_npz: dict[str, np.ndarray],
    etiqueta_x: str,
) -> None:
    """Desplegable secundario con métricas, curvas reales, dispersión y residuos."""
    with st.expander("Resultados de entrenamiento y evaluación", expanded=False):
        fila_csv = obtener_fila_metricas_experimento(df_metricas, tipo_exp)
        m_train = exp_cfg.get("metricas_entrenamiento", {})
        m_test = exp_cfg.get("metricas_prueba", {})
        hiper = exp_cfg.get("hiperparametros", {})
        params_fn = exp_cfg.get("parametros_funcion_real", {})

        def _val_metrica(clave_csv: str, diccionario: dict[str, Any], clave_json: str) -> Any:
            if fila_csv is not None and clave_csv in fila_csv and pd.notna(fila_csv[clave_csv]):
                return float(fila_csv[clave_csv])
            return diccionario.get(clave_json)

        tabla_eval = pd.DataFrame(
            [
                {
                    "Conjunto": "Entrenamiento",
                    "MSE": formatear_metadato(_val_metrica("MSE (Entrenamiento)", m_train, "mse"), decimales=8),
                    "RMSE": formatear_metadato(_val_metrica("RMSE (Entrenamiento)", m_train, "rmse"), decimales=8),
                    "MAE": formatear_metadato(_val_metrica("MAE (Entrenamiento)", m_train, "mae"), decimales=8),
                    "R²": formatear_metadato(_val_metrica("R2 (Entrenamiento)", m_train, "r2"), decimales=8),
                },
                {
                    "Conjunto": "Validación",
                    "MSE": "No disponible",
                    "RMSE": "No disponible",
                    "MAE": "No disponible",
                    "R²": "No disponible",
                },
                {
                    "Conjunto": "Prueba",
                    "MSE": formatear_metadato(_val_metrica("MSE (Prueba)", m_test, "mse"), decimales=8),
                    "RMSE": formatear_metadato(_val_metrica("RMSE (Prueba)", m_test, "rmse"), decimales=8),
                    "MAE": formatear_metadato(_val_metrica("MAE (Prueba)", m_test, "mae"), decimales=8),
                    "R²": formatear_metadato(_val_metrica("R2 (Prueba)", m_test, "r2"), decimales=8),
                },
            ]
        )
        st.dataframe(tabla_eval, hide_index=True, width="stretch")

        st.caption(
            f"Validación durante entrenamiento: no utilizada en el cuaderno original. · "
            f"Tamaño de lote (batch_size): {formatear_metadato(hiper.get('batch_size'))} · "
            f"Semilla aleatoria (random_state): {formatear_metadato(hiper.get('random_state'))} · "
            f"Ruido añadido: {formatear_metadato(params_fn.get('ruido'))}."
        )

        col_h1, col_h2 = st.columns(2, gap="large")
        with col_h1:
            if "loss" in historial:
                st.altair_chart(
                    _grafica_historial(
                        valores=historial["loss"],
                        valores_val=historial.get("val_loss"),
                        titulo="Evolución de la pérdida (MSE)",
                        etiqueta_y="MSE (entrenamiento)",
                        escala_log=(tipo_exp == "lineal"),
                    ),
                    width="stretch",
                )
            else:
                st.info("No se encontró la serie de pérdida en el historial exportado.")

        with col_h2:
            if "mae" in historial:
                st.altair_chart(
                    _grafica_historial(
                        valores=historial["mae"],
                        valores_val=historial.get("val_mae"),
                        titulo="Evolución del error absoluto medio (MAE)",
                        etiqueta_y="MAE (entrenamiento)",
                        escala_log=(tipo_exp == "lineal"),
                    ),
                    width="stretch",
                )
            else:
                st.info("No se encontró la serie de MAE en el historial exportado.")

        col_disp, col_res = st.columns(2, gap="large")
        with col_disp:
            st.altair_chart(
                _grafica_real_vs_predicho(datos_npz["y_test"], datos_npz["y_pred_test"]),
                width="stretch",
            )

        with col_res:
            mostrar_residuos = st.checkbox(
                "Mostrar gráfica de residuos en el conjunto de prueba",
                value=True,
                key=f"reg_mostrar_residuos_{tipo_exp}",
            )
            if mostrar_residuos:
                st.altair_chart(
                    _grafica_residuos(
                        datos_npz["x_test"],
                        datos_npz["y_test"],
                        datos_npz["y_pred_test"],
                        etiqueta_x=etiqueta_x,
                    ),
                    width="stretch",
                )
            else:
                st.info(
                    "Activa la casilla superior para visualizar la distribución de los residuos "
                    "a lo largo del dominio de prueba."
                )

        if tipo_exp == "lineal":
            st.write(
                "**Interpretación académica:** una única neurona lineal resulta suficiente para "
                "representar exactamente una función afín sin ruido, alcanzando errores residuales "
                "del orden de milésimas y un ajuste casi perfecto sobre el conjunto de prueba."
            )
        else:
            st.write(
                "**Interpretación académica:** la red densa multicapa con activaciones SELU logra "
                "reconstruir con alta fidelidad los ocho ciclos de la señal cosenoidal dentro del "
                "intervalo entrenado, aunque conserva pequeños errores residuales locales frente a "
                "la forma analítica exacta. Ninguna de las dos arquitecturas es universalmente "
                "superior, ya que cada una responde a la complejidad funcional del problema que modela."
            )


def render() -> None:
    """Renderiza la pestaña interactiva REGRESION."""
    st.subheader("Regresión con Redes Neuronales")
    st.caption(
        "Nota académica: ambos modelos exportados desde REGRESION.ipynb utilizan "
        "exclusivamente capas densas (no convolucionales) sin escalado externo."
    )

    opcion = st.radio(
        "Selecciona el experimento:",
        options=[
            "A. Regresión lineal (una neurona)",
            "B. Regresión no lineal — señal cosenoidal (red profunda)",
        ],
        horizontal=True,
        key="reg_selector_experimento",
    )
    tipo_exp: TipoExperimentoRegresion = (
        "lineal" if opcion.startswith("A.") else "coseno"
    )

    try:
        modelo = _obtener_modelo_regresion(tipo_exp)
        config, historial, df_metricas, datos_npz = _obtener_artefactos_regresion(tipo_exp)
        exp_cfg = obtener_config_experimento(config, tipo_exp)
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        st.error(f"No fue posible inicializar el experimento de regresión: {exc}")
        return

    resumen_params = obtener_resumen_parametros(modelo)
    _render_encabezado_experimento(tipo_exp, exp_cfg, resumen_params, modelo)

    # Controles interactivos de predicción y visualización limitados al dominio original
    x_min_dom, x_max_dom = obtener_rango_dominio(config, tipo_exp)
    etiqueta_x = "x" if tipo_exp == "lineal" else "Tiempo x (s)"
    etiqueta_y = "y" if tipo_exp == "lineal" else "Amplitud"

    st.markdown("#### Exploración interactiva y predicción puntual")
    with st.container(border=True):
        if tipo_exp == "coseno":
            col_x, col_zoom = st.columns([1.0, 1.3], gap="large")
            with col_zoom:
                rango_vis = st.slider(
                    "Intervalo visualizado de la señal (zoom dentro del dominio original)",
                    min_value=float(x_min_dom),
                    max_value=float(x_max_dom),
                    value=(float(x_min_dom), float(x_max_dom)),
                    step=0.05,
                    key="reg_zoom_coseno",
                )
            x_min_vis, x_max_vis = float(rango_vis[0]), float(rango_vis[1])
            if x_min_vis >= x_max_vis:
                x_min_vis, x_max_vis = x_min_dom, x_max_dom
            with col_x:
                x0 = float(
                    st.slider(
                        "Valor de entrada x a predecir",
                        min_value=float(x_min_dom),
                        max_value=float(x_max_dom),
                        value=0.0,
                        step=0.005,
                        format="%.3f",
                        key="reg_x0_coseno",
                    )
                )
        else:
            col_x, col_opts = st.columns([1.4, 1.0], gap="large")
            with col_x:
                x0 = float(
                    st.slider(
                        "Valor de entrada x a predecir (dominio original)",
                        min_value=float(x_min_dom),
                        max_value=float(x_max_dom),
                        value=0.0,
                        step=0.05,
                        format="%.2f",
                        key="reg_x0_lineal",
                    )
                )
            with col_opts:
                st.caption(
                    f"Dominio original del experimento: [{x_min_dom:.2f}, {x_max_dom:.2f}]. "
                    "La entrada se entrega en float32 sin normalización."
                )
            x_min_vis, x_max_vis = x_min_dom, x_max_dom

        mostrar_test = st.checkbox(
            "Superponer observaciones del conjunto de prueba",
            value=(tipo_exp == "lineal"),
            key=f"reg_mostrar_test_{tipo_exp}",
        )

        # Inferencia real mediante el modelo Keras preentrenado
        y_pred_x0 = float(predecir_regresion(modelo, [x0])[0])
        y_real_x0 = float(evaluar_funcion_teorica(tipo_exp, x0, config)[0])
        err_abs_x0 = abs(y_real_x0 - y_pred_x0)

        m1, m2, m3 = st.columns(3)
        m1.metric("Valor teórico en x", f"{y_real_x0:.6f}")
        m2.metric("Predicción neuronal en x", f"{y_pred_x0:.6f}")
        m3.metric("Error absoluto |y − ŷ|", f"{err_abs_x0:.6f}")

    # Preparación ordenada de curvas continuas
    x_curva, yr_curva, yp_curva = _ordenar_y_filtrar_curva(
        datos_npz["x_grid"],
        datos_npz["y_grid_real"],
        datos_npz["y_grid_pred"],
        x_min=x_min_vis,
        x_max=x_max_vis,
    )

    x_test_vis: np.ndarray | None = None
    y_test_vis: np.ndarray | None = None
    if mostrar_test:
        xt_1d = datos_npz["x_test"].reshape(-1)
        yt_1d = datos_npz["y_test"].reshape(-1)
        mask_t = (xt_1d >= x_min_vis) & (xt_1d <= x_max_vis)
        x_test_vis, y_test_vis = xt_1d[mask_t], yt_1d[mask_t]

    f_hz_titulo = formatear_metadato(
        exp_cfg.get("parametros_funcion_real", {}).get("f_hz"), " Hz", decimales=0
    )
    titulo_graf = (
        "Regresión lineal: función original frente a aproximación neuronal"
        if tipo_exp == "lineal"
        else f"Señal cosenoidal ({f_hz_titulo}): señal original frente a aproximación neuronal"
    )
    st.altair_chart(
        _grafica_funcion_y_prediccion(
            x_curva=x_curva,
            y_real_curva=yr_curva,
            y_pred_curva=yp_curva,
            x0=x0,
            y_real_x0=y_real_x0,
            y_pred_x0=y_pred_x0,
            etiqueta_x=etiqueta_x,
            etiqueta_y=etiqueta_y,
            titulo=titulo_graf,
            x_test=x_test_vis,
            y_test=y_test_vis,
        ),
        width="stretch",
    )

    # Resultados técnicos secundarios en sección desplegable
    _render_resultados_evaluacion(
        tipo_exp=tipo_exp,
        exp_cfg=exp_cfg,
        historial=historial,
        df_metricas=df_metricas,
        datos_npz=datos_npz,
        etiqueta_x=etiqueta_x,
    )

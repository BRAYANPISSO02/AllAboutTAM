"""Módulo interactivo para la pestaña SERIES TEMPORALES de TAM Lab."""

from __future__ import annotations

import random
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.series_temporales import (
    ARQUITECTURAS_DISPONIBLES,
    MODELOS_DISPONIBLES,
    ArquitecturaSerie,
    EstrategiaPrediccion,
    ModeloSerie,
    TipoExperimentoSerie,
    calcular_metricas_serie,
    cargar_configuracion_series,
    cargar_datos_series,
    cargar_historial_series,
    cargar_metricas_series,
    cargar_modelo_serie,
    crear_funcion_inferencia,
    obtener_config_experimento_serie,
    obtener_metricas_adicionales_historial,
    obtener_metricas_experimento_series,
    obtener_ventana_prueba,
    predecir_serie_temporal,
)

# Paleta sobria alineada con la identidad visual académica de TAM Lab
COLOR_NAVY = "#1E3A5F"
COLOR_AMBER = "#D97706"
COLOR_TEAL = "#0F766E"
COLOR_SLATE = "#6B7280"
COLOR_REAL_FUT = "#111827"

COLORES_PARTICION: dict[str, str] = {
    "Entrenamiento (70 %)": COLOR_NAVY,
    "Validación (15 %)": COLOR_AMBER,
    "Prueba (15 %)": COLOR_TEAL,
}

COLORES_MODELOS: dict[str, str] = {
    "DNN": "#2563EB",
    "RNN": "#DC2626",
    "LSTM": "#0F766E",
    "GRU": "#D97706",
    "Persistencia": "#6B7280",
}

ORDEN_MODELOS_TABLA: tuple[ModeloSerie, ...] = (
    "Persistencia",
    "DNN",
    "RNN",
    "LSTM",
    "GRU",
)


@st.cache_resource(show_spinner="Cargando modelo de series temporales...")
def _obtener_modelo_e_inferencia(
    experimento: TipoExperimentoSerie,
    arquitectura: ArquitecturaSerie,
) -> tuple[Any, Any]:
    """Carga y mantiene en caché el modelo Keras (`compile=False`) y su función de inferencia."""
    config = cargar_configuracion_series()
    modelo = cargar_modelo_serie(experimento, arquitectura, config=config)
    infer_fn = crear_funcion_inferencia(modelo)
    return modelo, infer_fn


@st.cache_data
def _obtener_artefactos_series(
    experimento: TipoExperimentoSerie,
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, list[float]]],
    pd.DataFrame,
    dict[str, np.ndarray],
]:
    """Carga en caché configuración, historiales, tabla de métricas CSV y arreglos NPZ."""
    config = cargar_configuracion_series()
    historiales = cargar_historial_series(experimento, config=config)
    df_metricas = cargar_metricas_series()
    datos_npz = cargar_datos_series(experimento, config=config)
    return config, historiales, df_metricas, datos_npz


def _formatear_entero(valor: int | float) -> str:
    """Formatea enteros con separador de miles en espacio fino."""
    return f"{int(valor):,}".replace(",", " ")


def _formatear_metrica(valor: float) -> str:
    """Formatea valores numéricos de error adaptándose a su orden de magnitud."""
    if np.isnan(valor):
        return "No disponible"
    if valor == 0.0:
        return "0.000000"
    if abs(valor) < 1e-3:
        return f"{valor:.6f}"
    return f"{valor:.6f}"


def _seleccionar_ventana_aleatoria(
    clave_widget: str,
    clave_estado: str,
    max_indice: int,
) -> None:
    """Callback para asignar una ventana aleatoria válida y persistirla en estado."""
    actual = int(st.session_state.get(clave_widget, 0))
    if max_indice <= 0:
        candidato = 0
    else:
        candidato = random.randint(0, max_indice)
        if candidato == actual:
            candidato = (candidato + random.randint(1, max_indice)) % (max_indice + 1)
    st.session_state[clave_widget] = candidato
    if clave_estado in st.session_state:
        st.session_state[clave_estado]["ventana"] = candidato


def _render_encabezado_experimento(
    tipo_exp: TipoExperimentoSerie,
    config: dict[str, Any],
    exp_cfg: dict[str, Any],
) -> None:
    """Presenta descripción académica y parámetros reales obtenidos del JSON."""
    fs_hz = int(config["fs_hz"])
    window = int(config["window"])
    horizon = int(config["horizon"])
    step = int(config["step"])
    split = config["split"]
    ventanas = exp_cfg["ventanas"]
    limites = exp_cfg["limites_particion"]
    scaler = exp_cfg["scaler"]
    early = config.get("early_stopping", {})

    col_desc, col_stats = st.columns([2.05, 1.05], gap="large")

    with col_desc:
        if tipo_exp == "determinista":
            st.markdown("#### A. Señal determinista")
            st.write(
                "Evalúa la predicción multihorizonte sobre una señal periódica determinista sin "
                "ruido. Al tratarse de una dinámica completamente regular, permite contrastar "
                "con claridad cómo capturan el patrón temporal las arquitecturas densas y "
                "recurrentes y cómo evoluciona la acumulación de error en la realimentación."
            )
        else:
            st.markdown("#### B. Señal compleja con tendencia, estacionalidad y ruido")
            st.write(
                "Evalúa la predicción multihorizonte sobre una serie temporal no estacionaria "
                "que combina tendencia lineal, componentes estacionales y ruido aleatorio. "
                "Representa un escenario más realista donde la capacidad de generalización frente "
                "al ruido resulta crítica al predecir 20 pasos hacia adelante."
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Frecuencia (Hz)", f"{fs_hz}")
        m2.metric("Entrada (muestras)", f"{window}")
        m3.metric("Horizonte (muestras)", f"{horizon}")
        m4.metric("Desplazamiento (muestras)", f"{step}")

        st.caption(
            f"División cronológica: {int(round(split['train'] * 100))} % entrenamiento "
            f"(muestras 0–{limites[0] - 1}), "
            f"{int(round(split['val'] * 100))} % validación "
            f"(muestras {limites[0]}–{limites[1] - 1}) y "
            f"{int(round(split['test'] * 100))} % prueba "
            f"(muestras {limites[1]}–{int(exp_cfg['num_muestras']) - 1}). · "
            f"Normalización: {config.get('normalizacion', 'StandardScaler ajustado solo con entrenamiento')}. · "
            f"Arquitecturas: {', '.join(ARQUITECTURAS_DISPONIBLES)} y predictor de referencia Persistencia."
        )

    with col_stats:
        with st.container(border=True):
            st.metric("Muestras totales", _formatear_entero(exp_cfg["num_muestras"]))
            st.caption(
                f"Ventanas generadas: {ventanas['train']} entrenamiento · "
                f"{ventanas['val']} validación · {ventanas['test']} prueba"
            )
            st.caption(
                f"Escalador (entrenamiento): media = {scaler['mean']:.6f} · "
                f"desv. est. = {scaler['scale']:.6f}"
            )
            st.caption(
                f"Entrenamiento: {config.get('optimizador', 'adam').upper()} · "
                f"pérdida {config.get('loss', 'mse').upper()} · "
                f"batch_size = {config.get('batch_size', 32)} · "
                f"máx. {config.get('epochs_max', 50)} épocas "
                f"(EarlyStopping paciencia = {early.get('patience', 10)})"
            )


def _grafica_senal_completa(
    t: np.ndarray,
    y: np.ndarray,
    limites_particion: list[int],
    t_min: float,
    t_max: float,
    titulo: str,
) -> alt.LayerChart:
    """Construye la gráfica interactiva de la señal completa diferenciando particiones."""
    lim_val, lim_test = int(limites_particion[0]), int(limites_particion[1])
    n = len(t)
    indices = np.arange(n)

    etiquetas = np.where(
        indices < lim_val,
        "Entrenamiento (70 %)",
        np.where(indices < lim_test, "Validación (15 %)", "Prueba (15 %)"),
    )

    mascara = (t >= t_min) & (t <= t_max)
    df_senal = pd.DataFrame(
        {
            "t": t[mascara],
            "y": y[mascara],
            "Partición": etiquetas[mascara],
        }
    )

    dominio_particiones = list(COLORES_PARTICION.keys())
    colores_particiones = list(COLORES_PARTICION.values())

    escala_x_senal = alt.Scale(
        domain=[float(t_min), float(t_max)],
        zero=False,
        nice=False,
    )

    linea = (
        alt.Chart(df_senal)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X(
                "t:Q",
                title="Tiempo t (s)",
                scale=escala_x_senal,
            ),
            y=alt.Y("y:Q", title="Amplitud de la señal", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "Partición:N",
                title="Partición cronológica",
                scale=alt.Scale(domain=dominio_particiones, range=colores_particiones),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Partición:N", title="Partición"),
                alt.Tooltip("t:Q", title="Tiempo (s)", format=".4f"),
                alt.Tooltip("y:Q", title="Amplitud", format=".5f"),
            ],
        )
    )

    cortes_visibles: list[dict[str, Any]] = []
    t_corte_val = float(t[lim_val])
    t_corte_test = float(t[lim_test])
    if t_min <= t_corte_val <= t_max:
        cortes_visibles.append(
            {"t": t_corte_val, "Etiqueta": f"Inicio validación (muestra {lim_val})"}
        )
    if t_min <= t_corte_test <= t_max:
        cortes_visibles.append(
            {"t": t_corte_test, "Etiqueta": f"Inicio prueba (muestra {lim_test})"}
        )

    capas: list[alt.Chart] = [linea]
    if cortes_visibles:
        df_cortes = pd.DataFrame(cortes_visibles)
        reglas = (
            alt.Chart(df_cortes)
            .mark_rule(color="#374151", strokeDash=[5, 4], strokeWidth=1.4)
            .encode(
                x=alt.X("t:Q", scale=escala_x_senal),
                tooltip=[
                    alt.Tooltip("Etiqueta:N", title="Límite"),
                    alt.Tooltip("t:Q", title="Tiempo (s)", format=".4f"),
                ],
            )
        )
        capas.append(reglas)

    return (
        alt.layer(*capas)
        .properties(title=titulo, height=310)
        .interactive()
        .configure_view(strokeWidth=0)
    )


def _grafica_ventana_prediccion(
    ventana_info: dict[str, Any],
    predicciones: dict[str, np.ndarray] | None,
    titulo: str,
) -> alt.LayerChart:
    """Grafica las 100 muestras históricas, las 20 futuras reales y las predicciones."""
    t_hist = np.asarray(ventana_info["t_hist"], dtype=np.float64)
    y_hist = np.asarray(ventana_info["y_hist"], dtype=np.float64)
    t_fut = np.asarray(ventana_info["t_fut"], dtype=np.float64)
    y_fut_real = np.asarray(ventana_info["y_fut_real"], dtype=np.float64)

    series_orden: list[str] = [
        "Historial conocido (100 muestras)",
        "Futuro real (20 muestras)",
    ]
    colores_orden: list[str] = [COLOR_NAVY, COLOR_REAL_FUT]
    trazos_orden: list[list[int]] = [[1, 0], [1, 0]]

    registros: list[dict[str, Any]] = [
        {
            "t": float(ti),
            "y": float(yi),
            "Serie": "Historial conocido (100 muestras)",
            "Paso": f"Histórico {idx + 1}",
        }
        for idx, (ti, yi) in enumerate(zip(t_hist, y_hist))
    ]
    registros.extend(
        {
            "t": float(ti),
            "y": float(yi),
            "Serie": "Futuro real (20 muestras)",
            "Paso": f"Horizonte +{idx + 1}",
        }
        for idx, (ti, yi) in enumerate(zip(t_fut, y_fut_real))
    )

    if predicciones:
        for nombre in MODELOS_DISPONIBLES:
            if nombre not in predicciones:
                continue
            y_pred = np.asarray(predicciones[nombre], dtype=np.float64)
            series_orden.append(nombre)
            colores_orden.append(COLORES_MODELOS[nombre])
            trazos_orden.append([6, 4] if nombre == "Persistencia" else [1, 0])
            registros.extend(
                {
                    "t": float(ti),
                    "y": float(yi),
                    "Serie": nombre,
                    "Paso": f"Horizonte +{idx + 1}",
                }
                for idx, (ti, yi) in enumerate(zip(t_fut, y_pred))
            )

    df_plot = pd.DataFrame(registros)

    # Dominios ajustados estrictamente a la ventana ejecutada (sin forzar cero en X ni en Y)
    x_min = float(t_hist[0])
    x_max = float(t_fut[-1])
    x_span = max(x_max - x_min, 1e-6)
    x_pad = x_span * 0.015
    escala_x = alt.Scale(
        domain=[x_min - x_pad, x_max + x_pad],
        zero=False,
        nice=False,
    )

    y_min = float(df_plot["y"].min())
    y_max = float(df_plot["y"].max())
    y_span = y_max - y_min
    y_pad = max(y_span * 0.12, 0.05)
    y_dom_min = y_min - y_pad
    y_dom_max = y_max + y_pad
    escala_y = alt.Scale(
        domain=[y_dom_min, y_dom_max],
        zero=False,
        nice=False,
    )

    df_fondo = pd.DataFrame(
        [
            {
                "t_inicio": float(t_hist[-1]),
                "t_fin": float(t_fut[-1]),
                "y_min": y_dom_min,
                "y_max": y_dom_max,
            }
        ]
    )
    banda_horizonte = (
        alt.Chart(df_fondo)
        .mark_rect(color="#E2E8F0", opacity=0.40)
        .encode(
            x=alt.X("t_inicio:Q", scale=escala_x),
            x2="t_fin:Q",
            y=alt.Y("y_min:Q", scale=escala_y),
            y2="y_max:Q",
        )
    )

    regla_frontera = (
        alt.Chart(pd.DataFrame([{"t": float(t_hist[-1])}]))
        .mark_rule(color="#475569", strokeDash=[5, 4], strokeWidth=1.6)
        .encode(
            x=alt.X("t:Q", scale=escala_x),
            tooltip=[
                alt.Tooltip("t:Q", title="Última muestra conocida (s)", format=".4f")
            ],
        )
    )

    lineas = (
        alt.Chart(df_plot)
        .mark_line(strokeWidth=2.3)
        .encode(
            x=alt.X(
                "t:Q",
                title="Tiempo t (s)",
                scale=escala_x,
                axis=alt.Axis(format=".3f"),
            ),
            y=alt.Y(
                "y:Q",
                title="Amplitud (escala original)",
                scale=escala_y,
            ),
            color=alt.Color(
                "Serie:N",
                title="Serie",
                scale=alt.Scale(domain=series_orden, range=colores_orden),
                legend=alt.Legend(orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "Serie:N",
                scale=alt.Scale(domain=series_orden, range=trazos_orden),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Serie:N", title="Serie"),
                alt.Tooltip("Paso:N", title="Posición"),
                alt.Tooltip("t:Q", title="Tiempo (s)", format=".4f"),
                alt.Tooltip("y:Q", title="Valor", format=".6f"),
            ],
        )
    )

    df_fut_pts = df_plot[df_plot["Serie"] != "Historial conocido (100 muestras)"]
    puntos_fut = (
        alt.Chart(df_fut_pts)
        .mark_point(size=40, filled=True)
        .encode(
            x=alt.X("t:Q", scale=escala_x),
            y=alt.Y("y:Q", scale=escala_y),
            color=alt.Color(
                "Serie:N",
                scale=alt.Scale(domain=series_orden, range=colores_orden),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Serie:N", title="Serie"),
                alt.Tooltip("Paso:N", title="Posición"),
                alt.Tooltip("t:Q", title="Tiempo (s)", format=".4f"),
                alt.Tooltip("y:Q", title="Valor", format=".6f"),
            ],
        )
    )

    return (
        alt.layer(banda_horizonte, regla_frontera, lineas, puntos_fut)
        .properties(title=titulo, height=360)
        .interactive()
        .configure_view(strokeWidth=0)
    )


def _grafica_historial_perdida(
    arquitectura: str,
    series_hist: dict[str, list[float]],
    mejor_epoca: int | None,
    escala_log: bool,
) -> alt.LayerChart:
    """Construye la curva real de `loss` y `val_loss` por época para una arquitectura."""
    registros: list[dict[str, Any]] = []
    if "loss" in series_hist:
        registros.extend(
            {"Época": idx, "Conjunto": "Entrenamiento (loss)", "Valor": val}
            for idx, val in enumerate(series_hist["loss"], start=1)
        )
    if "val_loss" in series_hist:
        registros.extend(
            {"Época": idx, "Conjunto": "Validación (val_loss)", "Valor": val}
            for idx, val in enumerate(series_hist["val_loss"], start=1)
        )

    df = pd.DataFrame(registros)
    usar_log = escala_log and not df.empty and bool(df["Valor"].min() > 0)
    escala_y = alt.Scale(type="log") if usar_log else alt.Scale()

    curvas = (
        alt.Chart(df)
        .mark_line(strokeWidth=2.0)
        .encode(
            x=alt.X("Época:Q", title="Época"),
            y=alt.Y("Valor:Q", title="Pérdida MSE (normalizada)", scale=escala_y),
            color=alt.Color(
                "Conjunto:N",
                title="Conjunto",
                scale=alt.Scale(
                    domain=["Entrenamiento (loss)", "Validación (val_loss)"],
                    range=[COLOR_NAVY, COLOR_AMBER],
                ),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Época:Q", title="Época"),
                alt.Tooltip("Conjunto:N", title="Conjunto"),
                alt.Tooltip("Valor:Q", title="Pérdida", format=".6f"),
            ],
        )
    )

    capas: list[alt.Chart] = [curvas]
    if mejor_epoca is not None:
        regla = (
            alt.Chart(pd.DataFrame([{"Época": int(mejor_epoca)}]))
            .mark_rule(color=COLOR_TEAL, strokeDash=[4, 4], strokeWidth=1.3)
            .encode(
                x="Época:Q",
                tooltip=[alt.Tooltip("Época:Q", title="Mejor época (EarlyStopping)")],
            )
        )
        capas.append(regla)

    titulo = f"{arquitectura} (mejor época: {mejor_epoca})" if mejor_epoca else arquitectura
    return (
        alt.layer(*capas)
        .properties(title=titulo, height=230)
        .configure_view(strokeWidth=0)
    )


def _grafica_comparacion_estrategias(
    df_exp: pd.DataFrame,
    metrica: str,
) -> alt.LayerChart:
    """Gráfica de barras agrupadas comparando predicción directa vs. recursiva."""
    col_dir = f"{metrica} Directo"
    col_rec = f"{metrica} Recursivo"

    registros: list[dict[str, Any]] = []
    valor_persistencia: float | None = None
    for modelo in ORDEN_MODELOS_TABLA:
        fila = df_exp[df_exp["Modelo"] == modelo]
        if fila.empty:
            continue
        v_dir = float(fila.iloc[0][col_dir])
        v_rec = float(fila.iloc[0][col_rec])
        if modelo == "Persistencia":
            valor_persistencia = v_dir
        registros.append({"Modelo": modelo, "Estrategia": "Directa", "Valor": v_dir})
        registros.append({"Modelo": modelo, "Estrategia": "Recursiva", "Valor": v_rec})

    df_bar = pd.DataFrame(registros)

    barras = (
        alt.Chart(df_bar)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(
                "Modelo:N",
                sort=list(ORDEN_MODELOS_TABLA),
                title="Arquitectura / línea base",
            ),
            xOffset=alt.XOffset("Estrategia:N"),
            y=alt.Y("Valor:Q", title=f"{metrica} global de prueba"),
            color=alt.Color(
                "Estrategia:N",
                title="Estrategia",
                scale=alt.Scale(
                    domain=["Directa", "Recursiva"],
                    range=[COLOR_NAVY, COLOR_AMBER],
                ),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Modelo:N", title="Modelo"),
                alt.Tooltip("Estrategia:N", title="Estrategia"),
                alt.Tooltip("Valor:Q", title=metrica, format=".6f"),
            ],
        )
    )

    capas: list[alt.Chart] = [barras]
    if valor_persistencia is not None:
        linea_pers = (
            alt.Chart(pd.DataFrame([{"Valor": valor_persistencia}]))
            .mark_rule(color=COLOR_SLATE, strokeDash=[5, 4], strokeWidth=1.5)
            .encode(
                y="Valor:Q",
                tooltip=[
                    alt.Tooltip(
                        "Valor:Q",
                        title=f"Referencia Persistencia ({metrica})",
                        format=".6f",
                    )
                ],
            )
        )
        capas.append(linea_pers)

    return (
        alt.layer(*capas)
        .properties(
            title=f"Comparación global de {metrica}: predicción directa frente a recursiva",
            height=290,
        )
        .configure_view(strokeWidth=0)
    )


def _grafica_mse_por_horizonte(
    datos_npz: dict[str, np.ndarray],
    estrategia_clave: str,
    titulo: str,
    escala_log: bool,
) -> alt.Chart:
    """Gráfica del MSE por paso de horizonte (1 a 20) desde los arreglos exportados en el NPZ."""
    horizonte = np.asarray(datos_npz["horizonte"], dtype=int)
    registros: list[dict[str, Any]] = []
    for modelo in ORDEN_MODELOS_TABLA:
        clave = f"mse_horizonte_{estrategia_clave}_{modelo}"
        if clave not in datos_npz:
            continue
        valores = np.asarray(datos_npz[clave], dtype=np.float64)
        for paso, mse_val in zip(horizonte, valores):
            registros.append(
                {
                    "Paso": int(paso),
                    "Modelo": modelo,
                    "MSE": float(mse_val),
                }
            )

    df_h = pd.DataFrame(registros)
    usar_log = escala_log and not df_h.empty and bool(df_h["MSE"].min() > 0)
    escala_y = alt.Scale(type="log") if usar_log else alt.Scale()

    modelos_dom = list(ORDEN_MODELOS_TABLA)
    colores_dom = [COLORES_MODELOS[m] for m in modelos_dom]
    trazos_dom = [[6, 4] if m == "Persistencia" else [1, 0] for m in modelos_dom]

    return (
        alt.Chart(df_h)
        .mark_line(point=True, strokeWidth=2.1)
        .encode(
            x=alt.X(
                "Paso:Q",
                title="Paso del horizonte (1 a 20)",
                scale=alt.Scale(domain=[1, int(horizonte[-1])]),
                axis=alt.Axis(tickMinStep=1),
            ),
            y=alt.Y("MSE:Q", title="MSE por paso", scale=escala_y),
            color=alt.Color(
                "Modelo:N",
                title="Modelo",
                scale=alt.Scale(domain=modelos_dom, range=colores_dom),
                legend=alt.Legend(orient="top"),
            ),
            strokeDash=alt.StrokeDash(
                "Modelo:N",
                scale=alt.Scale(domain=modelos_dom, range=trazos_dom),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Modelo:N", title="Modelo"),
                alt.Tooltip("Paso:Q", title="Paso del horizonte"),
                alt.Tooltip("MSE:Q", title="MSE", format=".6f"),
            ],
        )
        .properties(title=titulo, height=290)
        .interactive()
        .configure_view(strokeWidth=0)
    )


def _render_resultados_evaluacion(
    tipo_exp: TipoExperimentoSerie,
    exp_cfg: dict[str, Any],
    historiales: dict[str, dict[str, list[float]]],
    df_exp: pd.DataFrame,
    datos_npz: dict[str, np.ndarray],
) -> None:
    """Sección desplegable con métricas globales, curvas de pérdida y error por horizonte."""
    with st.expander("Resultados de entrenamiento y evaluación", expanded=False):
        st.markdown("##### Tabla comparativa global sobre el conjunto de prueba (97 ventanas)")
        modelos_cfg = exp_cfg["modelos"]
        filas_tabla: list[dict[str, Any]] = []
        for modelo in ORDEN_MODELOS_TABLA:
            coinc = df_exp[df_exp["Modelo"] == modelo]
            if coinc.empty:
                continue
            r = coinc.iloc[0]
            if modelo in modelos_cfg:
                epocas_txt = str(int(modelos_cfg[modelo]["epochs"]))
                mejor_txt = str(int(modelos_cfg[modelo]["mejor_epoca"]))
            else:
                epocas_txt = "—"
                mejor_txt = "—"
            filas_tabla.append(
                {
                    "Modelo": modelo,
                    "Parámetros": _formatear_entero(int(r["Parámetros"])),
                    "Épocas ejecutadas": epocas_txt,
                    "Mejor época": mejor_txt,
                    "MSE Directo": _formatear_metrica(float(r["MSE Directo"])),
                    "RMSE Directo": _formatear_metrica(float(r["RMSE Directo"])),
                    "MAE Directo": _formatear_metrica(float(r["MAE Directo"])),
                    "MSE Recursivo": _formatear_metrica(float(r["MSE Recursivo"])),
                    "RMSE Recursivo": _formatear_metrica(float(r["RMSE Recursivo"])),
                    "MAE Recursivo": _formatear_metrica(float(r["MAE Recursivo"])),
                }
            )

        st.dataframe(pd.DataFrame(filas_tabla), hide_index=True, width="stretch")
        st.caption(
            "Fuentes reales: `metricas_series_temporales.csv` (métricas globales en la escala "
            "original sobre las 97 ventanas de prueba) y `config_series_temporales.json` "
            "(número de parámetros, épocas ejecutadas y mejor época con EarlyStopping)."
        )

        # Curvas reales de pérdida de entrenamiento y validación
        st.markdown("##### Curvas reales de pérdida de entrenamiento y validación")
        escala_log_loss = st.checkbox(
            "Usar escala logarítmica en la pérdida (recomendado cuando varía varios órdenes de magnitud)",
            value=(tipo_exp == "determinista"),
            key=f"st_log_loss_{tipo_exp}",
        )

        fila1 = st.columns(2, gap="large")
        fila2 = st.columns(2, gap="large")
        cuadricula = [fila1[0], fila1[1], fila2[0], fila2[1]]
        for col, arq in zip(cuadricula, ARQUITECTURAS_DISPONIBLES):
            with col:
                if arq in historiales:
                    mejor_ep = modelos_cfg.get(arq, {}).get("mejor_epoca")
                    st.altair_chart(
                        _grafica_historial_perdida(
                            arquitectura=arq,
                            series_hist=historiales[arq],
                            mejor_epoca=int(mejor_ep) if mejor_ep is not None else None,
                            escala_log=escala_log_loss,
                        ),
                        width="stretch",
                    )
                else:
                    st.info(f"No se encontró historial exportado para {arq}.")

        metricas_extra = obtener_metricas_adicionales_historial(historiales)
        if metricas_extra:
            st.markdown("##### Otras métricas registradas en el historial")
            for nombre_met in metricas_extra:
                st.caption(f"Métrica adicional disponible en historial: `{nombre_met}`.")
        else:
            st.caption(
                "Los historiales JSON exportados registran exclusivamente la pérdida de "
                "entrenamiento (`loss`) y validación (`val_loss`) en escala normalizada; "
                "no contienen métricas adicionales."
            )

        # Comparación gráfica directa vs. recursiva + referencia de persistencia
        st.markdown("##### Comparación gráfica: predicción directa frente a recursiva y persistencia")
        metrica_barras = st.radio(
            "Métrica global a comparar:",
            options=["RMSE", "MSE", "MAE"],
            horizontal=True,
            key=f"st_metrica_barras_{tipo_exp}",
        )
        st.altair_chart(
            _grafica_comparacion_estrategias(df_exp, metrica=metrica_barras),
            width="stretch",
        )

        # Evolución del MSE por paso del horizonte (1 a 20)
        st.markdown("##### Evolución del MSE por horizonte (paso 1 a paso 20)")
        escala_log_h = st.checkbox(
            "Usar escala logarítmica en el MSE por horizonte",
            value=(tipo_exp == "determinista"),
            key=f"st_log_horizonte_{tipo_exp}",
        )
        ch1, ch2 = st.columns(2, gap="large")
        with ch1:
            st.altair_chart(
                _grafica_mse_por_horizonte(
                    datos_npz=datos_npz,
                    estrategia_clave="directo",
                    titulo="MSE por horizonte (1–20) — Predicción directa",
                    escala_log=escala_log_h,
                ),
                width="stretch",
            )
        with ch2:
            st.altair_chart(
                _grafica_mse_por_horizonte(
                    datos_npz=datos_npz,
                    estrategia_clave="recursivo",
                    titulo="MSE por horizonte (1–20) — Predicción recursiva",
                    escala_log=escala_log_h,
                ),
                width="stretch",
            )


def _render_interpretacion_academica(
    tipo_exp: TipoExperimentoSerie,
    df_exp: pd.DataFrame,
) -> None:
    """Presenta conclusiones académicas breves fundamentadas en los resultados reales."""
    st.markdown("#### Interpretación académica")

    metricas_por_modelo = {
        str(fila["Modelo"]): fila for _, fila in df_exp.iterrows()
    }
    pers = metricas_por_modelo.get("Persistencia")
    dnn = metricas_por_modelo.get("DNN")
    rnn = metricas_por_modelo.get("RNN")
    lstm = metricas_por_modelo.get("LSTM")
    gru = metricas_por_modelo.get("GRU")

    with st.container(border=True):
        if tipo_exp == "determinista" and all(
            m is not None for m in (pers, dnn, rnn, lstm, gru)
        ):
            st.write(
                f"**Resultados observados en la señal determinista:** en predicción directa, "
                f"LSTM logra el menor MSE global (`{float(lstm['MSE Directo']):.6f}`), seguida "
                f"muy de cerca por DNN (`{float(dnn['MSE Directo']):.6f}`) y GRU "
                f"(`{float(gru['MSE Directo']):.6f}`), mientras que RNN alcanza "
                f"`{float(rnn['MSE Directo']):.6f}`; las cuatro redes superan con amplitud a "
                f"Persistencia (`{float(pers['MSE Directo']):.6f}`). En predicción recursiva, "
                f"DNN (`{float(dnn['MSE Recursivo']):.6f}`) y LSTM (`{float(lstm['MSE Recursivo']):.6f}`) "
                f"conservan errores reducidos, pero GRU aumenta a `{float(gru['MSE Recursivo']):.6f}` "
                f"y RNN se degrada hasta `{float(rnn['MSE Recursivo']):.6f}` —superando incluso el "
                f"error de Persistencia— debido a la amplificación del error en los 20 pasos."
            )
        elif tipo_exp == "compleja" and all(
            m is not None for m in (pers, dnn, rnn, lstm, gru)
        ):
            st.write(
                f"**Resultados observados en la señal compleja:** en predicción directa, la red "
                f"densa DNN (11 924 parámetros) obtiene el menor error global "
                f"(`MSE = {float(dnn['MSE Directo']):.6f}`, `RMSE = {float(dnn['RMSE Directo']):.6f}`), "
                f"por encima de LSTM (`MSE = {float(lstm['MSE Directo']):.6f}`, 18 196 parámetros), "
                f"GRU (`{float(gru['MSE Directo']):.6f}`, 14 164 parámetros) y RNN "
                f"(`{float(rnn['MSE Directo']):.6f}`, 5 524 parámetros), logrando todas mejorar "
                f"frente a Persistencia (`{float(pers['MSE Directo']):.6f}`). En el modo recursivo, "
                f"la presencia de ruido y tendencia hace que DNN (`{float(dnn['MSE Recursivo']):.6f}`), "
                f"RNN (`{float(rnn['MSE Recursivo']):.6f}`) y GRU (`{float(gru['MSE Recursivo']):.6f}`) "
                f"superen el error de Persistencia, mientras que solo LSTM "
                f"(`{float(lstm['MSE Recursivo']):.6f}`) mantiene una ligera ventaja frente a dicha referencia."
            )

        st.markdown(
            """
- **Predicción directa frente a recursiva:** el esquema *directo* estima conjuntamente los 20 pasos futuros en una sola pasada hacia adelante a partir de las 100 muestras conocidas. El esquema *recursivo* utiliza únicamente el primer paso estimado, lo introduce al final de la ventana normalizada y repite el proceso 20 veces sin acceder a valores reales futuros.
- **Acumulación de errores durante la realimentación:** en predicción recursiva, las discrepancias introducidas en los primeros pasos pasan a formar parte de la entrada en pasos posteriores, por lo que los errores pueden acumularse y aumentar a lo largo del horizonte —aunque no necesariamente de forma estrictamente monótona en cada paso, ya que su evolución depende de la fase de la señal, el nivel de ruido y la estabilidad de cada arquitectura (como se aprecia en las curvas de MSE del paso 1 al paso 20).
- **Importancia de comparar contra persistencia:** el predictor de persistencia (repetir el último valor conocido con 0 parámetros) fija un umbral mínimo de referencia. Cuando una red neuronal no mejora a persistencia —como ocurre en varios modelos en modo recursivo sobre la señal compleja— queda en evidencia que el modelo no está aportando ganancia predictiva efectiva bajo esa estrategia.
- **Diferencias entre DNN, RNN, LSTM y GRU:** la **DNN** trata la ventana completa de 100 muestras como un vector plano mediante capas densas, accediendo simultáneamente a todos los instantes pasados; la **RNN simple** procesa la secuencia paso a paso con un único estado oculto recurrente (más propenso a inestabilidad); **LSTM** y **GRU** incorporan compuertas para regular la memoria temporal (con celda de estado en LSTM y una estructura más compacta en GRU).
- **Complejidad frente a desempeño:** un mayor número de parámetros o una arquitectura recurrente más sofisticada no garantiza mejores resultados. Con ventanas fijas de 100 muestras y ruido, una DNN más simple puede superar a LSTM o GRU en predicción directa, mientras que en otros escenarios o estrategias (como el modo recursivo en señal compleja o directo en determinista) LSTM resulta más estable. Ninguna arquitectura es universalmente superior; la elección depende de la estructura de la señal, el ruido y la estrategia de predicción.
            """
        )


def render() -> None:
    """Renderiza la cuarta pestaña interactiva SERIES TEMPORALES."""
    st.subheader("Predicción de series temporales con redes neuronales")
    st.caption(
        "Experimentos reales exportados desde PREDICCION_SERIES_TEMPORALES.ipynb "
        "(modelos preentrenados DNN, RNN, LSTM y GRU en CPU frente a la línea base de persistencia)."
    )

    opcion = st.radio(
        "Selecciona el experimento:",
        options=[
            "A. Señal determinista",
            "B. Señal compleja con tendencia, estacionalidad y ruido",
        ],
        horizontal=True,
        key="st_selector_experimento",
    )
    tipo_exp: TipoExperimentoSerie = (
        "determinista" if opcion.startswith("A.") else "compleja"
    )

    try:
        config, historiales, df_metricas, datos_npz = _obtener_artefactos_series(tipo_exp)
        exp_cfg = obtener_config_experimento_serie(config, tipo_exp)
        df_exp = obtener_metricas_experimento_series(df_metricas, tipo_exp)
    except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
        st.error(f"No fue posible cargar los artefactos de series temporales: {exc}")
        return

    window = int(config["window"])
    horizon = int(config["horizon"])
    scaler_mean = float(exp_cfg["scaler"]["mean"])
    scaler_scale = float(exp_cfg["scaler"]["scale"])
    limites_particion = list(exp_cfg["limites_particion"])
    total_ventanas_test = int(len(datos_npz["test_starts"]))
    max_ventana = total_ventanas_test - 1

    # 1. Descripción del experimento y características reales del JSON
    _render_encabezado_experimento(tipo_exp, config, exp_cfg)

    # 2. Visualización interactiva de la señal completa con particiones
    st.markdown("#### Visualización de la señal original")
    t_all = np.asarray(datos_npz["t"], dtype=np.float64)
    y_all = np.asarray(datos_npz["y"], dtype=np.float64)
    t_min_dom, t_max_dom = float(t_all[0]), float(t_all[-1])

    rango_t = st.slider(
        "Intervalo de tiempo visualizado t (s) — también puedes ampliar directamente con el ratón sobre la gráfica",
        min_value=t_min_dom,
        max_value=t_max_dom,
        value=(t_min_dom, t_max_dom),
        step=0.05,
        format="%.2f",
        key=f"st_zoom_senal_{tipo_exp}",
    )
    t_vis_min, t_vis_max = float(rango_t[0]), float(rango_t[1])
    if t_vis_min >= t_vis_max:
        t_vis_min, t_vis_max = t_min_dom, t_max_dom

    titulo_senal = (
        "Señal determinista completa con partición cronológica (70 % / 15 % / 15 %)"
        if tipo_exp == "determinista"
        else "Señal compleja (tendencia, estacionalidad y ruido) con partición cronológica (70 % / 15 % / 15 %)"
    )
    st.altair_chart(
        _grafica_senal_completa(
            t=t_all,
            y=y_all,
            limites_particion=limites_particion,
            t_min=t_vis_min,
            t_max=t_vis_max,
            titulo=titulo_senal,
        ),
        width="stretch",
    )

    # 3. Exploración interactiva y predicción real sobre ventanas de prueba
    st.markdown("#### Exploración interactiva y predicción")
    clave_estado = f"st_estado_{tipo_exp}"
    clave_ventana = f"st_ventana_{tipo_exp}"
    clave_estrategia = f"st_estrategia_{tipo_exp}"
    clave_arquitecturas = f"st_arquitecturas_{tipo_exp}"
    clave_resultado = f"st_resultado_{tipo_exp}"

    if clave_estado not in st.session_state:
        st.session_state[clave_estado] = {
            "ventana": 0,
            "estrategia": "Directa",
            "arquitecturas": ["DNN", "LSTM", "Persistencia"],
        }

    # Restaurar valores de los widgets desde el estado persistente del experimento
    # cuando el usuario cambia entre señal determinista y compleja y vuelve después
    estado_exp = st.session_state[clave_estado]
    if clave_ventana not in st.session_state:
        st.session_state[clave_ventana] = int(estado_exp["ventana"])
    if clave_estrategia not in st.session_state:
        st.session_state[clave_estrategia] = str(estado_exp["estrategia"])
    if clave_arquitecturas not in st.session_state:
        st.session_state[clave_arquitecturas] = list(estado_exp["arquitecturas"])

    with st.container(border=True):
        c_win, c_rand = st.columns([3.2, 1.0], gap="medium")
        with c_win:
            idx_ventana = int(
                st.slider(
                    f"Ventana del conjunto de prueba (0 a {max_ventana})",
                    min_value=0,
                    max_value=max_ventana,
                    step=1,
                    key=clave_ventana,
                )
            )
        with c_rand:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Ventana aleatoria",
                key=f"st_btn_aleatoria_{tipo_exp}",
                on_click=_seleccionar_ventana_aleatoria,
                args=(clave_ventana, clave_estado, max_ventana),
                width="stretch",
            )

        ventana_actual = obtener_ventana_prueba(
            datos_npz,
            indice_ventana=idx_ventana,
            window=window,
            horizon=horizon,
        )
        st.caption(
            f"Ventana #{idx_ventana} · Inicio en muestra global `{ventana_actual['inicio_muestra']}` "
            f"(historial conocido: muestras `{ventana_actual['inicio_muestra']}–{ventana_actual['fin_historial_muestra']}`, "
            f"t ∈ [{ventana_actual['t_hist'][0]:.3f}, {ventana_actual['t_hist'][-1]:.3f}] s · "
            f"horizonte futuro: muestras `{ventana_actual['fin_historial_muestra'] + 1}–{ventana_actual['fin_futuro_muestra']}`, "
            f"t ∈ [{ventana_actual['t_fut'][0]:.3f}, {ventana_actual['t_fut'][-1]:.3f}] s)."
        )

        c_est, c_arq = st.columns([1.05, 2.2], gap="large")
        with c_est:
            estrategia_ui = st.radio(
                "Estrategia de predicción:",
                options=["Directa", "Recursiva"],
                horizontal=True,
                key=clave_estrategia,
            )
        estrategia_clave: EstrategiaPrediccion = (
            "directa" if estrategia_ui == "Directa" else "recursiva"
        )

        with c_arq:
            seleccionadas: list[ModeloSerie] = st.multiselect(
                "Arquitecturas y línea base a evaluar:",
                options=list(MODELOS_DISPONIBLES),
                key=clave_arquitecturas,
            )

        # Persistir configuración actual de los controles de manera independiente por experimento
        estado_exp["ventana"] = idx_ventana
        estado_exp["estrategia"] = estrategia_ui
        estado_exp["arquitecturas"] = list(seleccionadas)

        ejecutar = st.button(
            "Ejecutar predicción",
            type="primary",
            key=f"st_btn_ejecutar_{tipo_exp}",
        )

    if ejecutar:
        if not seleccionadas:
            st.warning(
                "Selecciona al menos una arquitectura o Persistencia antes de ejecutar la predicción."
            )
        else:
            predicciones_ejec: dict[str, np.ndarray] = {}
            metricas_ventana: dict[str, dict[str, float]] = {}
            with st.spinner(
                f"Ejecutando inferencia {estrategia_clave} sobre la ventana #{idx_ventana}..."
            ):
                for nombre in MODELOS_DISPONIBLES:
                    if nombre not in seleccionadas:
                        continue
                    if nombre == "Persistencia":
                        y_pred = predecir_serie_temporal(
                            modelo=None,
                            arquitectura="Persistencia",
                            ventana_original=ventana_actual["y_hist"],
                            mean=scaler_mean,
                            scale=scaler_scale,
                            estrategia=estrategia_clave,
                            window=window,
                            horizon=horizon,
                        )
                    else:
                        modelo_keras, infer_fn = _obtener_modelo_e_inferencia(
                            tipo_exp, nombre
                        )
                        y_pred = predecir_serie_temporal(
                            modelo=modelo_keras,
                            arquitectura=nombre,
                            ventana_original=ventana_actual["y_hist"],
                            mean=scaler_mean,
                            scale=scaler_scale,
                            estrategia=estrategia_clave,
                            window=window,
                            horizon=horizon,
                            infer_fn=infer_fn,
                        )
                    predicciones_ejec[nombre] = y_pred
                    metricas_ventana[nombre] = calcular_metricas_serie(
                        ventana_actual["y_fut_real"], y_pred
                    )

            modelos_ordenados = tuple(
                m for m in MODELOS_DISPONIBLES if m in seleccionadas
            )
            st.session_state[clave_resultado] = {
                "ventana_idx": idx_ventana,
                "estrategia": estrategia_clave,
                "estrategia_ui": estrategia_ui,
                "arquitecturas": modelos_ordenados,
                "ventana_info": ventana_actual,
                "predicciones": predicciones_ejec,
                "metricas_ventana": metricas_ventana,
            }

    resultado = st.session_state.get(clave_resultado)
    modelos_sel_txt = (
        ", ".join(m for m in MODELOS_DISPONIBLES if m in seleccionadas)
        if seleccionadas
        else "Ninguno"
    )

    if resultado is not None:
        modelos_ejec_txt = ", ".join(resultado["arquitecturas"])
        seleccion_cambio = (
            resultado["ventana_idx"] != idx_ventana
            or resultado["estrategia"] != estrategia_clave
            or set(resultado["arquitecturas"]) != set(seleccionadas)
        )
        if seleccion_cambio:
            st.warning(
                f"**Cambios pendientes de ejecutar** · "
                f"**Configuración seleccionada:** ventana `#{idx_ventana}`, estrategia `{estrategia_ui}`, "
                f"modelos `{modelos_sel_txt}`. · "
                f"**Última configuración ejecutada (mostrada abajo):** ventana `#{resultado['ventana_idx']}`, "
                f"estrategia `{resultado['estrategia_ui']}`, modelos `{modelos_ejec_txt}`. "
                "Pulsa **Ejecutar predicción** para actualizar la gráfica y las métricas."
            )
        else:
            st.caption(
                f"Última configuración ejecutada (coincide con los controles actuales): "
                f"ventana `#{resultado['ventana_idx']}` · estrategia `{resultado['estrategia_ui']}` · "
                f"modelos: `{modelos_ejec_txt}`."
            )

        titulo_pred = (
            f"Ventana de prueba #{resultado['ventana_idx']} — Predicción "
            f"{resultado['estrategia_ui'].lower()} (100 muestras conocidas + 20 futuras)"
        )
        st.altair_chart(
            _grafica_ventana_prediccion(
                ventana_info=resultado["ventana_info"],
                predicciones=resultado["predicciones"],
                titulo=titulo_pred,
            ),
            width="stretch",
        )

        # Métricas locales de la ventana seleccionada vs. métricas globales de prueba
        sufijo_csv = "Directo" if resultado["estrategia"] == "directa" else "Recursivo"
        filas_local: list[dict[str, Any]] = []
        for nombre in MODELOS_DISPONIBLES:
            if nombre not in resultado["metricas_ventana"]:
                continue
            m_loc = resultado["metricas_ventana"][nombre]
            fila_glob = df_exp[df_exp["Modelo"] == nombre]
            mse_glob = (
                _formatear_metrica(float(fila_glob.iloc[0][f"MSE {sufijo_csv}"]))
                if not fila_glob.empty
                else "No disponible"
            )
            rmse_glob = (
                _formatear_metrica(float(fila_glob.iloc[0][f"RMSE {sufijo_csv}"]))
                if not fila_glob.empty
                else "No disponible"
            )
            mae_glob = (
                _formatear_metrica(float(fila_glob.iloc[0][f"MAE {sufijo_csv}"]))
                if not fila_glob.empty
                else "No disponible"
            )
            filas_local.append(
                {
                    "Modelo": nombre,
                    f"MSE (ventana #{resultado['ventana_idx']})": _formatear_metrica(m_loc["mse"]),
                    f"RMSE (ventana #{resultado['ventana_idx']})": _formatear_metrica(m_loc["rmse"]),
                    f"MAE (ventana #{resultado['ventana_idx']})": _formatear_metrica(m_loc["mae"]),
                    f"MSE global prueba ({sufijo_csv.lower()})": mse_glob,
                    f"RMSE global prueba ({sufijo_csv.lower()})": rmse_glob,
                    f"MAE global prueba ({sufijo_csv.lower()})": mae_glob,
                }
            )

        st.markdown(
            f"##### Métricas individuales de la ventana #{resultado['ventana_idx']} "
            f"frente a las métricas globales de prueba ({resultado['estrategia_ui'].lower()})"
        )
        st.dataframe(pd.DataFrame(filas_local), hide_index=True, width="stretch")
        st.caption(
            "Las tres primeras columnas numéricas corresponden exclusivamente a las 20 muestras "
            f"futuras de la ventana #{resultado['ventana_idx']}. Las tres columnas finales "
            f"muestran el promedio global sobre las {total_ventanas_test} ventanas del conjunto de "
            "prueba exportado en `metricas_series_temporales.csv`."
        )
    else:
        st.altair_chart(
            _grafica_ventana_prediccion(
                ventana_info=ventana_actual,
                predicciones=None,
                titulo=(
                    f"Vista previa de la ventana de prueba #{idx_ventana} "
                    "(100 muestras conocidas + 20 muestras futuras reales)"
                ),
            ),
            width="stretch",
        )
        st.info(
            "Configura la ventana, la estrategia (directa o recursiva) y las arquitecturas, y "
            "pulsa **Ejecutar predicción** para correr la inferencia real de los modelos."
        )

    # 4. Resultados globales de entrenamiento y evaluación (sección desplegable)
    _render_resultados_evaluacion(
        tipo_exp=tipo_exp,
        exp_cfg=exp_cfg,
        historiales=historiales,
        df_exp=df_exp,
        datos_npz=datos_npz,
    )

    # 5. Interpretación académica fundamentada en los resultados reales
    _render_interpretacion_academica(tipo_exp=tipo_exp, df_exp=df_exp)

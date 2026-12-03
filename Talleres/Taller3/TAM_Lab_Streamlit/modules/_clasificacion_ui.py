"""Componentes reutilizables de interfaz para los módulos de clasificación MNIST.

Centraliza la carga en caché de modelos y artefactos, las gráficas interactivas
y los bloques de visualización compartidos entre RED DENSA y RED CONVOLUCIONAL,
manteniendo claves de widgets independientes por pestaña.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.clasificacion import (
    CLASES_DIGITOS,
    RUTA_HISTORIAL_CONVOLUCIONAL,
    RUTA_HISTORIAL_DENSO,
    ResultadoPrediccion,
    ResultadoPreprocesamiento,
    cargar_configuracion_clasificacion,
    cargar_historial_entrenamiento,
    cargar_metricas_clasificacion,
    cargar_mnist_prueba,
    cargar_modelo_convolucional,
    cargar_modelo_denso,
    obtener_metricas_modelo,
    predecir_digito,
    preparar_muestra_mnist,
    preprocesar_imagen_externa,
)

COLOR_PRIMARIO = "#1E3A5F"
COLOR_SECUNDARIO = "#94A3B8"
COLOR_VALIDACION = "#D97706"
COLOR_CNN = "#0F766E"


@st.cache_resource(show_spinner="Cargando modelo preentrenado de Red Densa...")
def obtener_modelo_denso() -> Any:
    """Carga en caché el modelo denso preentrenado con `compile=False`."""
    return cargar_modelo_denso()


@st.cache_resource(show_spinner="Cargando modelo preentrenado de Red Convolucional...")
def obtener_modelo_convolucional() -> Any:
    """Carga en caché el modelo convolucional preentrenado con `compile=False`."""
    return cargar_modelo_convolucional()


@st.cache_data(show_spinner="Cargando muestras de prueba MNIST...")
def obtener_mnist_prueba() -> tuple[np.ndarray, np.ndarray]:
    """Carga en caché el conjunto de prueba de MNIST."""
    return cargar_mnist_prueba()


@st.cache_data
def obtener_artefactos_clasificacion() -> tuple[
    dict[str, Any],
    dict[str, list[float]],
    dict[str, list[float]],
    pd.DataFrame,
]:
    """Carga en caché la configuración, ambos historiales y la tabla de métricas."""
    config = cargar_configuracion_clasificacion()
    hist_dense = cargar_historial_entrenamiento(RUTA_HISTORIAL_DENSO)
    hist_conv = cargar_historial_entrenamiento(RUTA_HISTORIAL_CONVOLUCIONAL)
    df_metricas = cargar_metricas_clasificacion()
    return config, hist_dense, hist_conv, df_metricas


def imagen_28x28_para_visualizacion(matriz_norm: np.ndarray, escala: int = 8) -> Image.Image:
    """Amplía la matriz 28×28 con vecinos cercanos para mostrar píxeles nítidos."""
    arr_u8 = np.clip(matriz_norm * 255.0, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(arr_u8, mode="L")
    return img.resize((28 * escala, 28 * escala), Image.Resampling.NEAREST)


def texto_polaridad(prep: ResultadoPreprocesamiento) -> str:
    """Devuelve una explicación breve del estado de polaridad de la imagen."""
    if prep.modo_aplicado == "mnist_original":
        return "Formato MNIST original normalizado entre 0 y 1 (fondo negro, dígito blanco)."
    if prep.polaridad_invertida:
        return (
            "Se detectó fondo claro y se invirtió la polaridad automáticamente al formato "
            "MNIST (fondo negro, dígito blanco)."
        )
    return (
        "Se detectó fondo oscuro; se conservó la polaridad original (sin doble inversión)."
    )


def grafica_probabilidades(
    prediccion: ResultadoPrediccion,
    color_destacado: str = COLOR_PRIMARIO,
) -> alt.Chart:
    """Construye una gráfica de barras para las 10 probabilidades Softmax."""
    df_prob = pd.DataFrame(
        {
            "Dígito": [str(d) for d in CLASES_DIGITOS],
            "Probabilidad (%)": [float(p) * 100.0 for p in prediccion.probabilidades],
            "Destacado": [
                "Predicción" if d == prediccion.digito_predicho else "Otras clases"
                for d in CLASES_DIGITOS
            ],
        }
    )

    barras = (
        alt.Chart(df_prob)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Dígito:N", title="Dígito", axis=alt.Axis(labelAngle=0)),
            y=alt.Y(
                "Probabilidad (%):Q",
                title="Probabilidad asignada (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            color=alt.Color(
                "Destacado:N",
                scale=alt.Scale(
                    domain=["Predicción", "Otras clases"],
                    range=[color_destacado, COLOR_SECUNDARIO],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Dígito:N", title="Dígito"),
                alt.Tooltip("Probabilidad (%):Q", title="Probabilidad (%)", format=".2f"),
            ],
        )
        .properties(height=270)
    )

    etiquetas = barras.mark_text(
        align="center",
        baseline="bottom",
        dy=-4,
        fontSize=11,
        color="#1F2937",
    ).encode(
        text=alt.Text("Probabilidad (%):Q", format=".1f"),
    )

    return (barras + etiquetas).configure_view(strokeWidth=0)


def grafica_curva_historial(
    valores_train: list[float],
    valores_val: list[float] | None,
    titulo: str,
    etiqueta_y: str,
    formato_y: str = ".4f",
) -> alt.Chart:
    """Genera una curva de entrenamiento y validación desde el historial exportado."""
    registros: list[dict[str, Any]] = []
    for idx, val in enumerate(valores_train, start=1):
        registros.append({"Época": idx, "Serie": "Entrenamiento", "Valor": val})
    if valores_val is not None:
        for idx, val in enumerate(valores_val, start=1):
            registros.append({"Época": idx, "Serie": "Validación", "Valor": val})

    df_curva = pd.DataFrame(registros)

    return (
        alt.Chart(df_curva)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("Época:Q", title="Época", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("Valor:Q", title=etiqueta_y),
            color=alt.Color(
                "Serie:N",
                title="Conjunto",
                scale=alt.Scale(
                    domain=["Entrenamiento", "Validación"],
                    range=[COLOR_PRIMARIO, COLOR_VALIDACION],
                ),
            ),
            tooltip=[
                alt.Tooltip("Época:Q", title="Época"),
                alt.Tooltip("Serie:N", title="Conjunto"),
                alt.Tooltip("Valor:Q", title=etiqueta_y, format=formato_y),
            ],
        )
        .properties(title=titulo, height=255)
        .configure_view(strokeWidth=0)
    )


def grafica_comparativa_exactitud_barras(
    acc_dnn_train: float,
    acc_dnn_test: float,
    acc_cnn_train: float,
    acc_cnn_test: float,
) -> alt.Chart:
    """Genera una gráfica de barras comparando exactitud de entrenamiento y prueba."""
    df = pd.DataFrame(
        [
            {"Arquitectura": "Red Densa (DNN)", "Conjunto": "Entrenamiento", "Exactitud (%)": acc_dnn_train * 100.0},
            {"Arquitectura": "Red Densa (DNN)", "Conjunto": "Prueba (MNIST)", "Exactitud (%)": acc_dnn_test * 100.0},
            {"Arquitectura": "Red Convolucional (CNN)", "Conjunto": "Entrenamiento", "Exactitud (%)": acc_cnn_train * 100.0},
            {"Arquitectura": "Red Convolucional (CNN)", "Conjunto": "Prueba (MNIST)", "Exactitud (%)": acc_cnn_test * 100.0},
        ]
    )

    min_y = max(0.0, float(df["Exactitud (%)"].min()) - 2.5)
    min_y = float(np.floor(min_y))

    barras = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Conjunto:N", title="Conjunto evaluado", axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("Arquitectura:N"),
            y=alt.Y(
                "Exactitud (%):Q",
                title="Exactitud (%)",
                scale=alt.Scale(domain=[min_y, 100.5], clamp=True),
            ),
            color=alt.Color(
                "Arquitectura:N",
                title="Arquitectura",
                scale=alt.Scale(
                    domain=["Red Densa (DNN)", "Red Convolucional (CNN)"],
                    range=[COLOR_PRIMARIO, COLOR_CNN],
                ),
            ),
            tooltip=[
                alt.Tooltip("Arquitectura:N", title="Arquitectura"),
                alt.Tooltip("Conjunto:N", title="Conjunto"),
                alt.Tooltip("Exactitud (%):Q", title="Exactitud (%)", format=".2f"),
            ],
        )
        .properties(title="Exactitud global: DNN vs. CNN", height=265)
    )

    return barras.configure_view(strokeWidth=0)


def grafica_comparativa_validacion(
    hist_dense: dict[str, list[float]],
    hist_conv: dict[str, list[float]],
) -> alt.Chart | None:
    """Compara la exactitud de validación por época de DNN y CNN si existen las claves."""
    if "val_accuracy" not in hist_dense or "val_accuracy" not in hist_conv:
        return None

    registros: list[dict[str, Any]] = []
    for idx, val in enumerate(hist_dense["val_accuracy"], start=1):
        registros.append(
            {"Época": idx, "Arquitectura": "Red Densa (DNN)", "Exactitud (%)": val * 100.0}
        )
    for idx, val in enumerate(hist_conv["val_accuracy"], start=1):
        registros.append(
            {"Época": idx, "Arquitectura": "Red Convolucional (CNN)", "Exactitud (%)": val * 100.0}
        )

    df = pd.DataFrame(registros)
    min_y = max(0.0, float(np.floor(df["Exactitud (%)"].min() - 1.0)))

    return (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("Época:Q", title="Época", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y(
                "Exactitud (%):Q",
                title="Exactitud en validación (%)",
                scale=alt.Scale(domain=[min_y, 100.0]),
            ),
            color=alt.Color(
                "Arquitectura:N",
                title="Arquitectura",
                scale=alt.Scale(
                    domain=["Red Densa (DNN)", "Red Convolucional (CNN)"],
                    range=[COLOR_PRIMARIO, COLOR_CNN],
                ),
            ),
            tooltip=[
                alt.Tooltip("Época:Q", title="Época"),
                alt.Tooltip("Arquitectura:N", title="Arquitectura"),
                alt.Tooltip("Exactitud (%):Q", title="Exactitud (%)", format=".2f"),
            ],
        )
        .properties(title="Evolución de exactitud en validación", height=265)
        .configure_view(strokeWidth=0)
    )


def _seleccionar_muestra_aleatoria(clave_idx: str, total_muestras: int) -> None:
    """Callback para elegir un índice aleatorio independiente por pestaña."""
    rng = np.random.default_rng()
    st.session_state[clave_idx] = int(rng.integers(0, total_muestras))


def render_introduccion_clasificador(
    titulo: str,
    descripcion: str,
    arquitectura_texto: str,
    resumen_params: dict[str, int],
) -> None:
    """Renderiza el encabezado académico y conteo real de parámetros de un modelo."""
    st.subheader(titulo)

    col_texto, col_params = st.columns([2.25, 1.0], gap="large")
    with col_texto:
        st.write(descripcion)
        st.caption(arquitectura_texto)

    with col_params:
        with st.container(border=True):
            totales = resumen_params["totales"]
            entrenables = resumen_params["entrenables"]
            no_entrenables = resumen_params["no_entrenables"]
            st.metric("Parámetros entrenables", f"{entrenables:,}".replace(",", " "))
            if no_entrenables > 0:
                st.caption(
                    f"Parámetros totales: {totales:,} ({no_entrenables:,} no entrenables)."
                    .replace(",", " ")
                )
            else:
                st.caption(
                    f"Parámetros totales: {totales:,} (todos entrenables)."
                    .replace(",", " ")
                )


def render_panel_imagenes(prep: ResultadoPreprocesamiento) -> None:
    """Muestra una única presentación clara de la imagen original y la 28×28."""
    with st.container(border=True):
        col_orig, col_proc = st.columns(2, gap="medium")
        with col_orig:
            st.markdown("**Imagen original**")
            st.image(prep.imagen_original, width=190)
        with col_proc:
            st.markdown("**Entrada al modelo (28 × 28)**")
            st.image(imagen_28x28_para_visualizacion(prep.imagen_28x28), width=190)
        st.caption(texto_polaridad(prep))


def render_resultados_clasificacion(
    prep: ResultadoPreprocesamiento,
    pred: ResultadoPrediccion,
    etiqueta_real: int | None = None,
    mostrar_imagenes: bool = True,
    color_grafica: str = COLOR_PRIMARIO,
) -> None:
    """Presenta los resultados de inferencia sin duplicar las imágenes cuando ya se muestran."""
    st.markdown("#### Resultados de clasificación")

    col_resumen, col_grafica = st.columns([1.0, 1.45], gap="large")

    with col_resumen:
        with st.container(border=True):
            m1, m2 = st.columns(2)
            m1.metric("Dígito predicho", str(pred.digito_predicho))
            m2.metric("Probabilidad asignada", f"{pred.probabilidad_maxima * 100:.2f} %")

            if etiqueta_real is not None:
                st.markdown(f"**Etiqueta real (MNIST):** `{etiqueta_real}`")
                if pred.digito_predicho == etiqueta_real:
                    st.success("Acierto: la predicción coincide con la etiqueta real.")
                else:
                    st.error(
                        f"Error: el modelo predijo {pred.digito_predicho}, "
                        f"pero la etiqueta real es {etiqueta_real}."
                    )

            st.caption(
                "La probabilidad mostrada corresponde únicamente a la confianza del modelo "
                "para esta imagen individual y no representa su exactitud general."
            )

        if mostrar_imagenes:
            render_panel_imagenes(prep)

    with col_grafica:
        with st.container(border=True):
            st.markdown("**Distribución de probabilidades por dígito (0 a 9)**")
            st.altair_chart(
                grafica_probabilidades(pred, color_destacado=color_grafica),
                width="stretch",
            )


def render_selector_e_inferencia(
    modelo: Any,
    config: dict[str, Any],
    arquitectura: Literal["densa", "convolucional"],
    prefijo_clave: str,
    color_grafica: str = COLOR_PRIMARIO,
) -> tuple[ResultadoPreprocesamiento | None, ResultadoPrediccion | None, int | None]:
    """Renderiza selección MNIST/externa e inferencia sin duplicar imágenes en pantalla.

    Devuelve `(prep_activa, pred_activa, etiqueta_real)` cuando existe una clasificación
    activa, permitiendo reutilizar exactamente la misma imagen preprocesada en comparativas.
    """
    st.markdown("#### Selección de imagen para clasificar")
    fuente_imagen = st.radio(
        "Elige el origen de la imagen:",
        options=[
            "Muestra real del conjunto de prueba MNIST",
            "Imagen externa cargada por el usuario",
        ],
        horizontal=True,
        key=f"{prefijo_clave}fuente_imagen",
    )

    if fuente_imagen == "Muestra real del conjunto de prueba MNIST":
        try:
            x_test_raw, y_test = obtener_mnist_prueba()
        except Exception as exc:  # noqa: BLE001
            st.error(f"No fue posible cargar el conjunto de prueba MNIST: {exc}")
            return None, None, None

        total_muestras = len(y_test)
        clave_idx = f"{prefijo_clave}mnist_idx"
        if clave_idx not in st.session_state:
            st.session_state[clave_idx] = 0

        col_idx, col_rand, col_etq = st.columns(
            [1.4, 1.1, 1.0], vertical_alignment="bottom"
        )
        with col_idx:
            indice = int(
                st.number_input(
                    f"Índice de muestra MNIST (0 a {total_muestras - 1})",
                    min_value=0,
                    max_value=total_muestras - 1,
                    step=1,
                    key=clave_idx,
                )
            )
        with col_rand:
            st.button(
                "Seleccionar muestra aleatoria",
                on_click=_seleccionar_muestra_aleatoria,
                args=(clave_idx, total_muestras),
                key=f"{prefijo_clave}btn_aleatoria",
                width="stretch",
            )
        with col_etq:
            etiqueta_real = int(y_test[indice])
            st.info(f"Etiqueta real: **{etiqueta_real}**")

        prep = preparar_muestra_mnist(x_test_raw[indice])
        tensor = prep.tensor_denso if arquitectura == "densa" else prep.tensor_conv
        pred = predecir_digito(modelo, tensor)
        render_resultados_clasificacion(
            prep=prep,
            pred=pred,
            etiqueta_real=etiqueta_real,
            mostrar_imagenes=True,
            color_grafica=color_grafica,
        )
        return prep, pred, etiqueta_real

    # Modo imagen externa: una única presentación de original + preprocesada
    st.caption(
        "Puedes subir imágenes con fondo negro y número blanco o con fondo blanco y "
        "número negro (formatos PNG, JPG o JPEG). El sistema ajusta automáticamente "
        "la polaridad al formato requerido por el modelo."
    )
    archivo_subido = st.file_uploader(
        "Carga una imagen de dígito manuscrito",
        type=["png", "jpg", "jpeg"],
        key=f"{prefijo_clave}uploader_externo",
    )
    usar_centrado = st.checkbox(
        "Aplicar ajuste opcional de centrado y conservación de proporción (estilo MNIST)",
        value=False,
        key=f"{prefijo_clave}centrado_opcional",
        help=(
            "Por defecto se aplica el preprocesamiento exacto del cuaderno original. "
            "Activa esta opción si tu fotografía es rectangular o el número está descentrado."
        ),
    )

    clave_pred_ext = f"{prefijo_clave}prediccion_externa"
    if archivo_subido is None:
        st.info("Sube una imagen para previsualizar el preprocesamiento y clasificarla.")
        return None, None, None

    contenido_bytes = archivo_subido.getvalue()
    firma_actual = (hashlib.sha256(contenido_bytes).hexdigest(), usar_centrado)

    try:
        prep_ext = preprocesar_imagen_externa(
            contenido_bytes,
            config=config,
            centrar_digito=usar_centrado,
        )
    except ValueError as exc:
        st.error(str(exc))
        st.session_state.pop(clave_pred_ext, None)
        return None, None, None

    # Única presentación visual de las imágenes (antes y después de clasificar)
    render_panel_imagenes(prep_ext)

    if st.button(
        "Clasificar imagen",
        type="primary",
        key=f"{prefijo_clave}btn_clasificar",
    ):
        tensor = prep_ext.tensor_denso if arquitectura == "densa" else prep_ext.tensor_conv
        pred_ext = predecir_digito(modelo, tensor)
        st.session_state[clave_pred_ext] = (firma_actual, pred_ext)

    estado_guardado = st.session_state.get(clave_pred_ext)
    if estado_guardado is not None and estado_guardado[0] == firma_actual:
        pred_activa: ResultadoPrediccion = estado_guardado[1]
        render_resultados_clasificacion(
            prep=prep_ext,
            pred=pred_activa,
            etiqueta_real=None,
            mostrar_imagenes=False,
            color_grafica=color_grafica,
        )
        return prep_ext, pred_activa, None

    return prep_ext, None, None


def render_resultados_entrenamiento(
    historial: dict[str, list[float]],
    df_metricas: pd.DataFrame,
    identificador_modelo: str,
    nombre_legible: str,
    resumen_params: dict[str, int],
) -> None:
    """Desplegable con métricas reales de entrenamiento/prueba y curvas exportadas."""
    with st.expander("Resultados de entrenamiento y evaluación en MNIST", expanded=False):
        metricas_modelo = obtener_metricas_modelo(df_metricas, identificador_modelo)

        if metricas_modelo is not None:
            acc_train = float(metricas_modelo["Accuracy (Entrenamiento)"])
            loss_train = float(metricas_modelo["Loss (Entrenamiento)"])
            acc_test = float(metricas_modelo["Accuracy (Prueba)"])
            loss_test = float(metricas_modelo["Loss (Prueba)"])

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Exactitud (Entren.)", f"{acc_train * 100:.2f} %")
            c2.metric("Pérdida (Entren.)", f"{loss_train:.4f}")
            c3.metric("Exactitud (Prueba)", f"{acc_test * 100:.2f} %")
            c4.metric("Pérdida (Prueba)", f"{loss_test:.4f}")
            c5.metric(
                "Parámetros",
                f"{resumen_params['totales']:,}".replace(",", " "),
            )
            st.caption(
                f"Métricas reales de {nombre_legible} exportadas directamente desde el cuaderno "
                "original sobre MNIST (60 000 entrenamiento con 10 % validación y 10 000 prueba)."
            )
        else:
            st.warning(
                f"No se encontró la fila correspondiente a {nombre_legible} en el archivo de métricas."
            )

        col_loss, col_acc = st.columns(2, gap="large")
        with col_loss:
            if "loss" in historial:
                st.altair_chart(
                    grafica_curva_historial(
                        valores_train=historial["loss"],
                        valores_val=historial.get("val_loss"),
                        titulo="Evolución de la pérdida (Loss)",
                        etiqueta_y="Pérdida",
                        formato_y=".4f",
                    ),
                    width="stretch",
                )
            else:
                st.info("El historial exportado no contiene la clave de pérdida.")

        with col_acc:
            if "accuracy" in historial:
                acc_train_pct = [v * 100.0 for v in historial["accuracy"]]
                acc_val_pct = (
                    [v * 100.0 for v in historial["val_accuracy"]]
                    if "val_accuracy" in historial
                    else None
                )
                st.altair_chart(
                    grafica_curva_historial(
                        valores_train=acc_train_pct,
                        valores_val=acc_val_pct,
                        titulo="Evolución de la exactitud (Accuracy)",
                        etiqueta_y="Exactitud (%)",
                        formato_y=".2f",
                    ),
                    width="stretch",
                )
            else:
                st.info("El historial exportado no contiene la clave de exactitud.")

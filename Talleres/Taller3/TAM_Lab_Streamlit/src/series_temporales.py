"""Lógica de carga, lectura de artefactos e inferencia para series temporales.

Basado en `03_TRABAJO-CLASES/PREDICCION_SERIES_TEMPORALES.ipynb` y en los
artefactos reales exportados en `models/series_temporales/` y `results/`.

Este módulo no depende de Streamlit para mantener separada la lógica
matemática, de carga e inferencia respecto a la interfaz gráfica.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.utils import MODELS_DIR, RESULTS_DIR

TipoExperimentoSerie = Literal["determinista", "compleja"]
ArquitecturaSerie = Literal["DNN", "RNN", "LSTM", "GRU"]
ModeloSerie = Literal["DNN", "RNN", "LSTM", "GRU", "Persistencia"]
EstrategiaPrediccion = Literal["directa", "recursiva"]

# Parámetros experimentales base definidos en PREDICCION_SERIES_TEMPORALES.ipynb
SEMILLA: int = 42
FRECUENCIA_MUESTREO_HZ: int = 1000
VENTANA_ENTRADA: int = 100
HORIZONTE_PREDICCION: int = 20
PASO_VENTANA: int = 5

ARQUITECTURAS_DISPONIBLES: tuple[ArquitecturaSerie, ...] = ("DNN", "RNN", "LSTM", "GRU")
MODELOS_DISPONIBLES: tuple[ModeloSerie, ...] = (
    "DNN",
    "RNN",
    "LSTM",
    "GRU",
    "Persistencia",
)
EXPERIMENTOS_SERIES: tuple[TipoExperimentoSerie, ...] = ("determinista", "compleja")

RUTA_MODELOS_SERIES: Path = MODELS_DIR / "series_temporales"
RUTA_CONFIG_SERIES: Path = RESULTS_DIR / "config_series_temporales.json"
RUTA_METRICAS_SERIES: Path = RESULTS_DIR / "metricas_series_temporales.csv"


def _importar_tensorflow_cpu() -> Any:
    """Importa TensorFlow configurado para inferencia exclusiva en CPU."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import tensorflow as tf  # noqa: PLC0415

    return tf


def cargar_configuracion_series(
    ruta: Path = RUTA_CONFIG_SERIES,
) -> dict[str, Any]:
    """Carga el archivo `config_series_temporales.json` exportado desde Colab."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de configuración de series temporales en {ruta}."
        )
    with ruta.open("r", encoding="utf-8") as archivo:
        return json.load(archivo)


def obtener_config_experimento_serie(
    config: dict[str, Any],
    experimento: TipoExperimentoSerie,
) -> dict[str, Any]:
    """Recupera el bloque de configuración correspondiente a un experimento."""
    experimentos = config.get("experimentos", {})
    if experimento not in experimentos:
        raise KeyError(
            f"El experimento '{experimento}' no está definido en config_series_temporales.json."
        )
    return experimentos[experimento]


def ruta_modelo_serie(
    experimento: TipoExperimentoSerie,
    arquitectura: ArquitecturaSerie,
    config: dict[str, Any] | None = None,
) -> Path:
    """Devuelve la ruta definitiva del modelo Keras preentrenado."""
    cfg = config if config is not None else cargar_configuracion_series()
    exp_cfg = obtener_config_experimento_serie(cfg, experimento)
    modelos_cfg = exp_cfg.get("modelos", {})
    if arquitectura not in modelos_cfg:
        raise KeyError(
            f"La arquitectura '{arquitectura}' no está registrada para '{experimento}'."
        )
    nombre_archivo = modelos_cfg[arquitectura]["archivo"]
    return RUTA_MODELOS_SERIES / nombre_archivo


def cargar_modelo_serie(
    experimento: TipoExperimentoSerie,
    arquitectura: ArquitecturaSerie,
    config: dict[str, Any] | None = None,
) -> Any:
    """Carga el modelo `.keras` en CPU con `compile=False` y valida sus dimensiones."""
    cfg = config if config is not None else cargar_configuracion_series()
    exp_cfg = obtener_config_experimento_serie(cfg, experimento)
    modelo_cfg = exp_cfg["modelos"][arquitectura]
    ruta = RUTA_MODELOS_SERIES / modelo_cfg["archivo"]
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el modelo preentrenado en {ruta}.")

    tf = _importar_tensorflow_cpu()
    modelo = tf.keras.models.load_model(ruta, compile=False)

    forma_in_esperada = tuple(modelo_cfg["input_shape"])
    forma_out_esperada = tuple(modelo_cfg["output_shape"])
    if tuple(modelo.input_shape) != forma_in_esperada:
        raise ValueError(
            f"Dimensión de entrada inesperada en {ruta.name}: "
            f"{modelo.input_shape} (se esperaba {forma_in_esperada})."
        )
    if tuple(modelo.output_shape) != forma_out_esperada:
        raise ValueError(
            f"Dimensión de salida inesperada en {ruta.name}: "
            f"{modelo.output_shape} (se esperaba {forma_out_esperada})."
        )
    return modelo


def crear_funcion_inferencia(modelo: Any) -> Any:
    """Compila el paso forward en grafo TensorFlow para acelerar inferencia en CPU."""
    tf = _importar_tensorflow_cpu()

    @tf.function(reduce_retracing=True)
    def _ejecutar(x_tensor: Any) -> Any:
        return modelo(x_tensor, training=False)

    return _ejecutar


def cargar_historial_series(
    experimento: TipoExperimentoSerie,
    config: dict[str, Any] | None = None,
) -> dict[str, dict[str, list[float]]]:
    """Carga el historial JSON real de entrenamiento y validación del experimento."""
    cfg = config if config is not None else cargar_configuracion_series()
    exp_cfg = obtener_config_experimento_serie(cfg, experimento)
    ruta_hist = RESULTS_DIR / exp_cfg["archivo_historial"]
    if not ruta_hist.exists():
        raise FileNotFoundError(f"No se encontró el historial en {ruta_hist}.")
    with ruta_hist.open("r", encoding="utf-8") as archivo:
        bruto = json.load(archivo)

    historiales: dict[str, dict[str, list[float]]] = {}
    for arquitectura, series in bruto.items():
        if isinstance(series, dict):
            historiales[arquitectura] = {
                clave: [float(v) for v in valores]
                for clave, valores in series.items()
                if isinstance(valores, list)
            }
    return historiales


def cargar_metricas_series(
    ruta: Path = RUTA_METRICAS_SERIES,
) -> pd.DataFrame:
    """Carga la tabla consolidada de métricas exportadas (`metricas_series_temporales.csv`)."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de métricas en {ruta}."
        )
    return pd.read_csv(ruta)


def obtener_metricas_experimento_series(
    df_metricas: pd.DataFrame,
    experimento: TipoExperimentoSerie,
) -> pd.DataFrame:
    """Filtra las métricas globales de prueba correspondientes a un experimento."""
    if "Experimento" not in df_metricas.columns:
        raise KeyError("La columna 'Experimento' no existe en metricas_series_temporales.csv.")
    filtrado = df_metricas[
        df_metricas["Experimento"].astype(str).str.lower() == experimento.lower()
    ].copy()
    return filtrado.reset_index(drop=True)


def cargar_datos_series(
    experimento: TipoExperimentoSerie,
    config: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Carga los arreglos reales del archivo NPZ con `allow_pickle=False`."""
    cfg = config if config is not None else cargar_configuracion_series()
    exp_cfg = obtener_config_experimento_serie(cfg, experimento)
    ruta_npz = RESULTS_DIR / exp_cfg["archivo_datos"]
    if not ruta_npz.exists():
        raise FileNotFoundError(f"No se encontró el archivo NPZ en {ruta_npz}.")

    datos: dict[str, np.ndarray] = {}
    with np.load(ruta_npz, allow_pickle=False) as archivo_npz:
        for clave in archivo_npz.files:
            datos[clave] = np.asarray(archivo_npz[clave])
    return datos


def normalizar_serie(valores: np.ndarray, mean: float, scale: float) -> np.ndarray:
    """Aplica la estandarización `z = (x - mean) / scale` del experimento."""
    if scale == 0.0:
        raise ValueError("El parámetro 'scale' del escalador no puede ser cero.")
    arr = np.asarray(valores, dtype=np.float64)
    return ((arr - float(mean)) / float(scale)).astype(np.float32)


def desnormalizar_serie(
    valores_norm: np.ndarray,
    mean: float,
    scale: float,
) -> np.ndarray:
    """Recupera la escala original mediante `x = z * scale + mean`."""
    arr = np.asarray(valores_norm, dtype=np.float64)
    return (arr * float(scale) + float(mean)).astype(np.float32)


def obtener_ventana_prueba(
    datos_npz: dict[str, np.ndarray],
    indice_ventana: int,
    window: int = VENTANA_ENTRADA,
    horizon: int = HORIZONTE_PREDICCION,
) -> dict[str, Any]:
    """Extrae tiempos reales, historial conocido y futuro real de una ventana de prueba.

    `test_starts[i]` almacena el índice global en `t` e `y` donde comienza la ventana
    histórica de `window` muestras; las `horizon` muestras futuras corresponden a
    `[inicio + window, inicio + window + horizon)`.
    """
    test_starts = datos_npz["test_starts"]
    total_ventanas = int(len(test_starts))
    if not (0 <= indice_ventana < total_ventanas):
        raise IndexError(
            f"Índice de ventana fuera de rango: {indice_ventana} (permitido: 0..{total_ventanas - 1})."
        )

    t = np.asarray(datos_npz["t"], dtype=np.float64)
    inicio = int(test_starts[indice_ventana])
    fin_hist = inicio + int(window)
    fin_fut = fin_hist + int(horizon)
    if fin_fut > len(t):
        raise ValueError(
            f"La ventana {indice_ventana} (inicio={inicio}) excede la longitud de la señal ({len(t)})."
        )

    return {
        "indice_ventana": int(indice_ventana),
        "inicio_muestra": inicio,
        "fin_historial_muestra": fin_hist - 1,
        "fin_futuro_muestra": fin_fut - 1,
        "t_hist": t[inicio:fin_hist],
        "y_hist": np.asarray(datos_npz["x_test"][indice_ventana], dtype=np.float32).reshape(-1),
        "t_fut": t[fin_hist:fin_fut],
        "y_fut_real": np.asarray(datos_npz["y_test"][indice_ventana], dtype=np.float32).reshape(-1),
    }


def predecir_persistencia(
    ventana_original: np.ndarray,
    horizon: int = HORIZONTE_PREDICCION,
) -> np.ndarray:
    """Repite el último valor conocido de la ventana durante `horizon` pasos."""
    arr = np.asarray(ventana_original, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("La ventana de entrada para persistencia está vacía.")
    return np.full(int(horizon), float(arr[-1]), dtype=np.float32)


def _preparar_tensor_entrada(
    ventana_norm_2d: np.ndarray,
    arquitectura: ArquitecturaSerie,
) -> np.ndarray:
    """Ajusta la forma del tensor normalizado según la arquitectura (`(B, 100)` o `(B, 100, 1)`)."""
    if arquitectura == "DNN":
        return ventana_norm_2d.astype(np.float32, copy=False)
    return ventana_norm_2d.astype(np.float32, copy=False)[..., np.newaxis]


def _ejecutar_paso_modelo(
    modelo: Any,
    tensor_entrada: np.ndarray,
    infer_fn: Any | None = None,
) -> np.ndarray:
    """Ejecuta una inferencia real del modelo Keras y devuelve un arreglo NumPy `float32`."""
    tf = _importar_tensorflow_cpu()
    tf_input = tf.convert_to_tensor(tensor_entrada, dtype=tf.float32)
    if infer_fn is not None:
        salida = infer_fn(tf_input).numpy()
    else:
        salida = modelo(tf_input, training=False).numpy()
    return np.asarray(salida, dtype=np.float32)


def predecir_directa(
    modelo: Any,
    arquitectura: ArquitecturaSerie,
    ventana_original: np.ndarray,
    mean: float,
    scale: float,
    window: int = VENTANA_ENTRADA,
    horizon: int = HORIZONTE_PREDICCION,
    infer_fn: Any | None = None,
) -> np.ndarray:
    """Ejecuta predicción directa: las `horizon` salidas en una única inferencia."""
    arr = np.asarray(ventana_original, dtype=np.float64).reshape(-1)
    if arr.size != int(window):
        raise ValueError(
            f"La ventana de entrada debe contener exactamente {window} muestras (recibidas: {arr.size})."
        )

    ventana_norm = normalizar_serie(arr, mean=mean, scale=scale).reshape(1, int(window))
    tensor_in = _preparar_tensor_entrada(ventana_norm, arquitectura)
    salida_norm = _ejecutar_paso_modelo(modelo, tensor_in, infer_fn=infer_fn)
    if salida_norm.shape != (1, int(horizon)):
        raise ValueError(
            f"Salida inesperada en predicción directa ({arquitectura}): "
            f"{salida_norm.shape} (se esperaba {(1, int(horizon))})."
        )
    return desnormalizar_serie(salida_norm[0], mean=mean, scale=scale)


def predecir_recursiva(
    modelo: Any,
    arquitectura: ArquitecturaSerie,
    ventana_original: np.ndarray,
    mean: float,
    scale: float,
    window: int = VENTANA_ENTRADA,
    horizon: int = HORIZONTE_PREDICCION,
    infer_fn: Any | None = None,
) -> np.ndarray:
    """Ejecuta predicción recursiva realimentando únicamente la primera salida en cada paso.

    En ninguno de los `horizon` pasos se utilizan muestras futuras reales como entrada.
    """
    arr = np.asarray(ventana_original, dtype=np.float64).reshape(-1)
    if arr.size != int(window):
        raise ValueError(
            f"La ventana de entrada debe contener exactamente {window} muestras (recibidas: {arr.size})."
        )

    ventana_norm = normalizar_serie(arr, mean=mean, scale=scale).reshape(1, int(window))
    predicciones_norm = np.empty(int(horizon), dtype=np.float32)

    for paso in range(int(horizon)):
        tensor_in = _preparar_tensor_entrada(ventana_norm, arquitectura)
        salida_norm = _ejecutar_paso_modelo(modelo, tensor_in, infer_fn=infer_fn)
        if salida_norm.shape != (1, int(horizon)):
            raise ValueError(
                f"Salida inesperada en predicción recursiva ({arquitectura}): "
                f"{salida_norm.shape} (se esperaba {(1, int(horizon))})."
            )
        primer_paso = salida_norm[0, 0]
        predicciones_norm[paso] = primer_paso
        ventana_norm = np.concatenate(
            [ventana_norm[:, 1:], np.array([[primer_paso]], dtype=np.float32)],
            axis=1,
        )

    return desnormalizar_serie(predicciones_norm, mean=mean, scale=scale)


def predecir_serie_temporal(
    modelo: Any | None,
    arquitectura: ModeloSerie,
    ventana_original: np.ndarray,
    mean: float,
    scale: float,
    estrategia: EstrategiaPrediccion = "directa",
    window: int = VENTANA_ENTRADA,
    horizon: int = HORIZONTE_PREDICCION,
    infer_fn: Any | None = None,
) -> np.ndarray:
    """Ejecuta inferencia directa, recursiva o de persistencia sobre una ventana."""
    if arquitectura == "Persistencia":
        return predecir_persistencia(ventana_original, horizon=horizon)
    if modelo is None:
        raise ValueError(
            f"Se requiere una instancia cargada del modelo Keras para '{arquitectura}'."
        )
    if estrategia == "directa":
        return predecir_directa(
            modelo=modelo,
            arquitectura=arquitectura,
            ventana_original=ventana_original,
            mean=mean,
            scale=scale,
            window=window,
            horizon=horizon,
            infer_fn=infer_fn,
        )
    if estrategia == "recursiva":
        return predecir_recursiva(
            modelo=modelo,
            arquitectura=arquitectura,
            ventana_original=ventana_original,
            mean=mean,
            scale=scale,
            window=window,
            horizon=horizon,
            infer_fn=infer_fn,
        )
    raise ValueError(f"Estrategia de predicción no soportada: '{estrategia}'.")


def calcular_metricas_serie(
    y_real: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calcula MSE, RMSE y MAE en la escala original sobre arreglos 1D o 2D."""
    real = np.asarray(y_real, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if real.shape != pred.shape:
        raise ValueError(
            f"Formas incompatibles al calcular métricas: {real.shape} vs. {pred.shape}."
        )
    errores = real - pred
    mse = float(np.mean(errores ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errores)))
    return {"mse": mse, "rmse": rmse, "mae": mae}


def obtener_metricas_adicionales_historial(
    historiales: dict[str, dict[str, list[float]]],
) -> list[str]:
    """Devuelve nombres de métricas adicionales presentes en el historial más allá de `loss`."""
    adicionales: list[str] = []
    for series in historiales.values():
        for clave in series:
            if clave in ("loss", "val_loss") or clave.startswith("val_"):
                continue
            if clave not in adicionales:
                adicionales.append(clave)
    return adicionales

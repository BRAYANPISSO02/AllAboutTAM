"""Lógica de carga, lectura de artefactos e inferencia para regresión (lineal y coseno).

Basado en `03_TRABAJO-CLASES/REGRESION.ipynb` y en los artefactos reales
exportados en `models/regresion/` y `results/`.

Todos los parámetros matemáticos, rangos de dominio, arquitecturas y métricas
se recuperan dinámicamente desde los archivos exportados sin valores inventados.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.utils import MODELS_DIR, RESULTS_DIR

TipoExperimentoRegresion = Literal["lineal", "coseno"]

RUTA_MODELOS_REGRESION: Path = MODELS_DIR / "regresion"
RUTA_CONFIG_REGRESION: Path = RESULTS_DIR / "config_regresion.json"
RUTA_METRICAS_REGRESION: Path = RESULTS_DIR / "metricas_regresion.csv"


def _importar_tensorflow_cpu() -> Any:
    """Importa TensorFlow configurado para inferencia exclusiva en CPU."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import tensorflow as tf  # noqa: PLC0415

    return tf


def formatear_metadato(
    valor: Any,
    sufijo: str = "",
    decimales: int | None = None,
) -> str:
    """Formatea un metadato exportado indicando 'No disponible' si es None/null."""
    if valor is None:
        return "No disponible"
    if isinstance(valor, bool):
        return "Sí" if valor else "No"
    if isinstance(valor, (int, np.integer)) and decimales is None:
        return f"{int(valor):,}".replace(",", " ") + sufijo
    if isinstance(valor, (int, float, np.floating)):
        if decimales is not None:
            return f"{float(valor):.{decimales}f}{sufijo}"
        return f"{float(valor):g}{sufijo}"
    return f"{valor}{sufijo}"


def cargar_configuracion_regresion(
    ruta: Path = RUTA_CONFIG_REGRESION,
) -> dict[str, Any]:
    """Carga el archivo `config_regresion.json` exportado desde Google Colab."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de configuración de regresión en {ruta}."
        )
    with ruta.open("r", encoding="utf-8") as archivo:
        return json.load(archivo)


def obtener_config_experimento(
    config: dict[str, Any],
    tipo_experimento: TipoExperimentoRegresion,
) -> dict[str, Any]:
    """Recupera el bloque de configuración correspondiente a un experimento."""
    experimentos = config.get("experimentos", {})
    if tipo_experimento not in experimentos:
        raise KeyError(
            f"El experimento '{tipo_experimento}' no está definido en config_regresion.json."
        )
    return experimentos[tipo_experimento]


def cargar_modelo_regresion(
    tipo_experimento: TipoExperimentoRegresion,
    config: dict[str, Any] | None = None,
) -> Any:
    """Carga el modelo `.keras` del experimento usando `compile=False` en CPU."""
    cfg = config if config is not None else cargar_configuracion_regresion()
    exp_cfg = obtener_config_experimento(cfg, tipo_experimento)

    nombre_archivo = exp_cfg.get("archivo_modelo")
    if not nombre_archivo:
        raise ValueError(
            f"No se especificó 'archivo_modelo' para '{tipo_experimento}'."
        )

    ruta_modelo = RUTA_MODELOS_REGRESION / nombre_archivo
    if not ruta_modelo.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo preentrenado en {ruta_modelo}."
        )

    tf = _importar_tensorflow_cpu()
    modelo = tf.keras.models.load_model(ruta_modelo, compile=False)

    forma_in = tuple(exp_cfg.get("input_shape", [None, 1]))
    forma_out = tuple(exp_cfg.get("output_shape", [None, 1]))
    if tuple(modelo.input_shape) != forma_in:
        raise ValueError(
            f"Dimensión de entrada inesperada en {ruta_modelo.name}: "
            f"{modelo.input_shape} (se esperaba {forma_in})."
        )
    if tuple(modelo.output_shape) != forma_out:
        raise ValueError(
            f"Dimensión de salida inesperada en {ruta_modelo.name}: "
            f"{modelo.output_shape} (se esperaba {forma_out})."
        )
    return modelo


def obtener_resumen_parametros(modelo: Any) -> dict[str, int]:
    """Devuelve parámetros totales, entrenables y no entrenables reales del modelo."""
    entrenables = int(
        sum(int(np.prod(peso.shape)) for peso in modelo.trainable_weights)
    )
    no_entrenables = int(
        sum(int(np.prod(peso.shape)) for peso in modelo.non_trainable_weights)
    )
    return {
        "totales": int(modelo.count_params()),
        "entrenables": entrenables,
        "no_entrenables": no_entrenables,
    }


def extraer_pesos_modelo_lineal(modelo: Any) -> dict[str, float]:
    """Extrae pendiente e intercepto aprendidos directamente desde la capa densa."""
    pesos = modelo.layers[-1].get_weights()
    if len(pesos) < 2:
        raise ValueError("El modelo lineal no contiene pesos y sesgo en su capa final.")
    return {
        "m_estimado": float(np.asarray(pesos[0]).ravel()[0]),
        "b_estimado": float(np.asarray(pesos[1]).ravel()[0]),
    }


def cargar_historial_regresion(
    tipo_experimento: TipoExperimentoRegresion,
    config: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Carga el historial JSON real de entrenamiento del experimento."""
    cfg = config if config is not None else cargar_configuracion_regresion()
    exp_cfg = obtener_config_experimento(cfg, tipo_experimento)
    ruta_hist = RESULTS_DIR / exp_cfg["archivo_historial"]
    if not ruta_hist.exists():
        raise FileNotFoundError(f"No se encontró el historial en {ruta_hist}.")
    with ruta_hist.open("r", encoding="utf-8") as archivo:
        datos = json.load(archivo)
    return {
        clave: [float(v) for v in valores]
        for clave, valores in datos.items()
        if isinstance(valores, list)
    }


def cargar_metricas_regresion(
    ruta: Path = RUTA_METRICAS_REGRESION,
) -> pd.DataFrame:
    """Carga la tabla consolidada de métricas exportada (`metricas_regresion.csv`)."""
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo de métricas en {ruta}.")
    return pd.read_csv(ruta)


def obtener_fila_metricas_experimento(
    df_metricas: pd.DataFrame,
    tipo_experimento: TipoExperimentoRegresion,
) -> dict[str, Any] | None:
    """Recupera la fila de métricas de un experimento a partir del CSV."""
    if "Experimento" not in df_metricas.columns:
        return None
    coincidencias = df_metricas[
        df_metricas["Experimento"].astype(str).str.lower() == tipo_experimento.lower()
    ]
    if coincidencias.empty:
        return None
    fila = coincidencias.iloc[0]
    return {col: fila[col] for col in df_metricas.columns}


def cargar_datos_experimento(
    tipo_experimento: TipoExperimentoRegresion,
    config: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Carga los arreglos reales del archivo NPZ con `allow_pickle=False`.

    Normaliza todos los arreglos de salida a 1D (`(N,)`) y conserva las entradas
    en 1D (`x_*_1d`) y en forma `(N, 1)` `float32` (`x_*`) para evitar cualquier
    error de broadcasting al calcular residuos o graficar curvas ordenadas.
    """
    cfg = config if config is not None else cargar_configuracion_regresion()
    exp_cfg = obtener_config_experimento(cfg, tipo_experimento)
    ruta_npz = RESULTS_DIR / exp_cfg["archivo_datos"]
    if not ruta_npz.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de datos y predicciones en {ruta_npz}."
        )

    datos: dict[str, np.ndarray] = {}
    with np.load(ruta_npz, allow_pickle=False) as archivo_npz:
        for clave in archivo_npz.files:
            arr = np.asarray(archivo_npz[clave], dtype=np.float32)
            if clave.startswith("x_"):
                datos[clave] = arr.reshape(-1, 1)
            else:
                datos[clave] = arr.reshape(-1)
    return datos


def obtener_rango_dominio(
    config: dict[str, Any],
    tipo_experimento: TipoExperimentoRegresion,
) -> tuple[float, float]:
    """Recupera el intervalo original `[x_min, x_max]` desde `config_regresion.json`."""
    exp_cfg = obtener_config_experimento(config, tipo_experimento)
    rango = exp_cfg["parametros_funcion_real"]["rango_x"]
    return float(rango[0]), float(rango[1])


def evaluar_funcion_teorica(
    tipo_experimento: TipoExperimentoRegresion,
    valores_x: float | np.ndarray,
    config: dict[str, Any],
) -> np.ndarray:
    """Evalúa la función teórica original utilizando los parámetros de `config_regresion.json`."""
    exp_cfg = obtener_config_experimento(config, tipo_experimento)
    params = exp_cfg["parametros_funcion_real"]
    x_arr = np.asarray(valores_x, dtype=np.float64).reshape(-1)

    if tipo_experimento == "lineal":
        m = float(params["m"])
        b = float(params["b"])
        return m * x_arr + b
    if tipo_experimento == "coseno":
        f_hz = float(params["f_hz"])
        return np.cos(2.0 * np.pi * f_hz * x_arr)
    raise ValueError(f"Experimento no soportado: {tipo_experimento}")


def predecir_regresion(
    modelo: Any,
    valores_x: float | list[float] | np.ndarray,
) -> np.ndarray:
    """Ejecuta inferencia sin escalado sobre entradas `float32` de forma `(N, 1)`."""
    x_tensor = np.asarray(valores_x, dtype=np.float32).reshape(-1, 1)
    salida = modelo(x_tensor, training=False).numpy()
    return np.asarray(salida, dtype=np.float32).reshape(-1)


def calcular_residuos(y_real: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Calcula los residuos `y_real - y_pred` en 1D evitando errores de broadcasting."""
    real_1d = np.asarray(y_real, dtype=np.float64).reshape(-1)
    pred_1d = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if real_1d.shape != pred_1d.shape:
        raise ValueError(
            f"Formas incompatibles al calcular residuos: {real_1d.shape} vs. {pred_1d.shape}."
        )
    return real_1d - pred_1d


def calcular_metricas_regresion(
    y_real: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calcula MSE, RMSE, MAE y R² en 1D sin riesgo de broadcasting."""
    real_1d = np.asarray(y_real, dtype=np.float64).reshape(-1)
    pred_1d = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    residuos = calcular_residuos(real_1d, pred_1d)
    mse = float(np.mean(residuos ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuos)))
    ss_res = float(np.sum(residuos ** 2))
    ss_tot = float(np.sum((real_1d - np.mean(real_1d)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def verificar_equivalencia_npz(
    modelo: Any,
    datos_npz: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compara las predicciones locales del modelo contra `y_pred_test` del NPZ."""
    y_pred_local = predecir_regresion(modelo, datos_npz["x_test"])
    y_pred_ref = np.asarray(datos_npz["y_pred_test"], dtype=np.float32).reshape(-1)
    diffs = np.abs(y_pred_local.astype(np.float64) - y_pred_ref.astype(np.float64))
    return {
        "muestras": int(len(y_pred_ref)),
        "diff_max_abs": float(np.max(diffs)),
        "diff_mean_abs": float(np.mean(diffs)),
    }

"""Lógica de carga, preprocesamiento e inferencia para clasificación MNIST (MLP y CNN).

Basado en `03_TRABAJO-CLASES/RED_DENSA_CONVOLUCIONAL.ipynb` y en la configuración
técnica exportada en `results/config_clasificacion.json`.

Este módulo no depende de Streamlit para mantener separada la interfaz gráfica
de la lógica matemática y computacional, y está diseñado para reutilizarse
directamente en la pestaña RED CONVOLUCIONAL en la siguiente etapa.
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from src.utils import MODELS_DIR, RESULTS_DIR

# Configuración base del problema MNIST
TAMANO_IMAGEN_MNIST: tuple[int, int] = (28, 28)
DIM_ENTRADA_DENSA: int = 28 * 28
FORMA_ENTRADA_CONV: tuple[int, int, int] = (28, 28, 1)
CLASES_DIGITOS: tuple[int, ...] = tuple(range(10))

# Rutas definitivas de artefactos exportados desde Google Colab
RUTA_MODELO_DENSO: Path = MODELS_DIR / "red_densa" / "modelo_denso.keras"
RUTA_MODELO_CONVOLUCIONAL: Path = (
    MODELS_DIR / "red_convolucional" / "modelo_convolucional.keras"
)
RUTA_HISTORIAL_DENSO: Path = RESULTS_DIR / "history_dense.json"
RUTA_HISTORIAL_CONVOLUCIONAL: Path = RESULTS_DIR / "history_conv.json"
RUTA_METRICAS_CLASIFICACION: Path = RESULTS_DIR / "metricas_clasificacion.csv"
RUTA_CONFIG_CLASIFICACION: Path = RESULTS_DIR / "config_clasificacion.json"


@dataclass(frozen=True)
class ResultadoPreprocesamiento:
    """Resultado estandarizado del preprocesamiento de una imagen de dígito."""

    imagen_original: Image.Image
    imagen_28x28: np.ndarray
    tensor_denso: np.ndarray
    tensor_conv: np.ndarray
    polaridad_invertida: bool
    media_original: float
    modo_aplicado: str


@dataclass(frozen=True)
class ResultadoPrediccion:
    """Salida estructurada de una inferencia individual sobre las 10 clases."""

    digito_predicho: int
    probabilidad_maxima: float
    probabilidades: np.ndarray


def _importar_tensorflow_cpu() -> Any:
    """Importa TensorFlow configurado para inferencia exclusiva en CPU."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    import tensorflow as tf  # noqa: PLC0415

    return tf


def cargar_configuracion_clasificacion(
    ruta: Path = RUTA_CONFIG_CLASIFICACION,
) -> dict[str, Any]:
    """Carga el archivo JSON de configuración técnica exportado desde Colab."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de configuración técnica en {ruta}."
        )
    with ruta.open("r", encoding="utf-8") as archivo:
        return json.load(archivo)


def cargar_historial_entrenamiento(ruta: Path) -> dict[str, list[float]]:
    """Carga el historial de entrenamiento exportado desde JSON."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el historial de entrenamiento en {ruta}."
        )
    with ruta.open("r", encoding="utf-8") as archivo:
        historial = json.load(archivo)
    return {
        clave: [float(valor) for valor in valores]
        for clave, valores in historial.items()
        if isinstance(valores, list)
    }


def cargar_metricas_clasificacion(
    ruta: Path = RUTA_METRICAS_CLASIFICACION,
) -> pd.DataFrame:
    """Carga la tabla comparativa de métricas exportada desde el notebook."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de métricas en {ruta}."
        )
    return pd.read_csv(ruta)


def obtener_metricas_modelo(
    df_metricas: pd.DataFrame,
    identificador: str,
) -> dict[str, float | str] | None:
    """Obtiene la fila de métricas de un modelo específico a partir del CSV."""
    if "Modelo" not in df_metricas.columns:
        return None
    coincidencias = df_metricas[
        df_metricas["Modelo"].astype(str).str.contains(identificador, case=False, na=False)
    ]
    if coincidencias.empty:
        return None
    fila = coincidencias.iloc[0]
    return {col: fila[col] for col in df_metricas.columns}


def cargar_modelo_keras(
    ruta: Path,
    forma_entrada_esperada: tuple[int | None, ...],
    forma_salida_esperada: tuple[int | None, ...] = (None, 10),
) -> Any:
    """Carga un modelo `.keras` preentrenado con `compile=False` y valida sus formas."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo preentrenado en {ruta}."
        )
    tf = _importar_tensorflow_cpu()
    modelo = tf.keras.models.load_model(ruta, compile=False)

    if tuple(modelo.input_shape) != forma_entrada_esperada:
        raise ValueError(
            f"Dimensión de entrada inesperada en {ruta.name}: "
            f"{modelo.input_shape} (se esperaba {forma_entrada_esperada})."
        )
    if tuple(modelo.output_shape) != forma_salida_esperada:
        raise ValueError(
            f"Dimensión de salida inesperada en {ruta.name}: "
            f"{modelo.output_shape} (se esperaba {forma_salida_esperada})."
        )
    return modelo


def cargar_modelo_denso(ruta: Path = RUTA_MODELO_DENSO) -> Any:
    """Carga el modelo preentrenado de red neuronal densa (`modelo_denso.keras`)."""
    return cargar_modelo_keras(
        ruta=ruta,
        forma_entrada_esperada=(None, DIM_ENTRADA_DENSA),
        forma_salida_esperada=(None, 10),
    )


def cargar_modelo_convolucional(ruta: Path = RUTA_MODELO_CONVOLUCIONAL) -> Any:
    """Carga el modelo preentrenado convolucional (`modelo_convolucional.keras`)."""
    return cargar_modelo_keras(
        ruta=ruta,
        forma_entrada_esperada=(None, *FORMA_ENTRADA_CONV),
        forma_salida_esperada=(None, 10),
    )


def obtener_resumen_parametros(modelo: Any) -> dict[str, int]:
    """Calcula parámetros totales, entrenables y no entrenables reales del modelo."""
    entrenables = int(
        sum(int(np.prod(peso.shape)) for peso in modelo.trainable_weights)
    )
    no_entrenables = int(
        sum(int(np.prod(peso.shape)) for peso in modelo.non_trainable_weights)
    )
    totales = int(modelo.count_params())
    return {
        "totales": totales,
        "entrenables": entrenables,
        "no_entrenables": no_entrenables,
    }


def cargar_mnist_prueba() -> tuple[np.ndarray, np.ndarray]:
    """Carga el conjunto de prueba oficial de MNIST (`x_test_raw`, `y_test`)."""
    tf = _importar_tensorflow_cpu()
    (_, _), (x_test_raw, y_test) = tf.keras.datasets.mnist.load_data()
    return x_test_raw, y_test


def preparar_muestra_mnist(imagen_raw: np.ndarray) -> ResultadoPreprocesamiento:
    """Prepara una imagen real de MNIST aplicando la normalización original del notebook.

    En el notebook original (`RED_DENSA_CONVOLUCIONAL.ipynb`), las imágenes del
    conjunto de prueba se normalizan con `x_test_raw.astype('float32') / 255.0`
    sin inversión ni alteración adicional.
    """
    arr_uint8 = np.asarray(imagen_raw, dtype=np.uint8)
    if arr_uint8.shape != TAMANO_IMAGEN_MNIST:
        raise ValueError(
            f"La muestra MNIST debe tener forma {TAMANO_IMAGEN_MNIST}, "
            f"pero se recibió {arr_uint8.shape}."
        )

    img_original = Image.fromarray(arr_uint8, mode="L")
    img_norm = arr_uint8.astype(np.float32) / 255.0

    return ResultadoPreprocesamiento(
        imagen_original=img_original,
        imagen_28x28=img_norm,
        tensor_denso=img_norm.reshape(1, DIM_ENTRADA_DENSA),
        tensor_conv=img_norm.reshape(1, *FORMA_ENTRADA_CONV),
        polaridad_invertida=False,
        media_original=float(np.mean(arr_uint8)),
        modo_aplicado="mnist_original",
    )


def _abrir_imagen_segura(fuente: Path | str | bytes | BinaryIO) -> Image.Image:
    """Abre y valida una imagen externa rechazando archivos dañados o vacíos."""
    try:
        if isinstance(fuente, (str, Path)):
            img = Image.open(fuente)
        elif isinstance(fuente, bytes):
            if not fuente:
                raise ValueError("El archivo cargado está vacío.")
            img = Image.open(io.BytesIO(fuente))
        else:
            contenido = fuente.read()
            if not contenido:
                raise ValueError("El archivo cargado está vacío.")
            img = Image.open(io.BytesIO(contenido))
        img.load()
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "No fue posible leer la imagen. Verifica que el archivo sea un PNG, JPG o JPEG válido y no esté dañado."
        ) from exc

    if img.width <= 0 or img.height <= 0:
        raise ValueError("La imagen no tiene dimensiones válidas.")
    return img


def _convertir_a_escala_grises(imagen: Image.Image) -> Image.Image:
    """Convierte a escala de grises gestionando adecuadamente transparencias (canal alfa)."""
    if imagen.mode in ("RGBA", "LA") or (
        imagen.mode == "P" and "transparency" in imagen.info
    ):
        rgba = imagen.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.float32)
        alfa = arr[..., 3]
        mascara_visible = alfa > 20.0
        if not np.any(mascara_visible):
            raise ValueError(
                "La imagen es completamente transparente y no contiene ningún dígito visible."
            )
        brillo_trazo = float(np.mean(arr[..., :3][mascara_visible]))
        fondo = (255, 255, 255, 255) if brillo_trazo < 128.0 else (0, 0, 0, 255)
        lienzo = Image.new("RGBA", rgba.size, fondo)
        combinada = Image.alpha_composite(lienzo, rgba)
        return combinada.convert("L")

    return imagen.convert("L")


def _centrar_y_conservar_proporcion(img_gray_invertida: np.ndarray) -> np.ndarray:
    """Recorta el trazo, escala conservando proporción a 20×20 y centra en 28×28 (estilo MNIST)."""
    mascara = img_gray_invertida > 0.15
    if not np.any(mascara):
        return img_gray_invertida

    filas = np.where(np.any(mascara, axis=1))[0]
    cols = np.where(np.any(mascara, axis=0))[0]
    y0, y1 = int(filas[0]), int(filas[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1

    recorte = img_gray_invertida[y0:y1, x0:x1]
    alto, ancho = recorte.shape
    escala = 20.0 / max(alto, ancho)
    nuevo_alto = max(1, int(round(alto * escala)))
    nuevo_ancho = max(1, int(round(ancho * escala)))

    recorte_pil = Image.fromarray(
        np.clip(recorte * 255.0, 0, 255).astype(np.uint8), mode="L"
    )
    redim = np.asarray(
        recorte_pil.resize((nuevo_ancho, nuevo_alto), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0

    lienzo = np.zeros(TAMANO_IMAGEN_MNIST, dtype=np.float32)
    off_y = (28 - nuevo_alto) // 2
    off_x = (28 - nuevo_ancho) // 2
    lienzo[off_y : off_y + nuevo_alto, off_x : off_x + nuevo_ancho] = redim

    # Ajuste fino por centro de masa hacia el centro geométrico (13.5, 13.5)
    suma_total = float(np.sum(lienzo))
    if suma_total > 0.0:
        yy, xx = np.indices(TAMANO_IMAGEN_MNIST)
        cy = float(np.sum(yy * lienzo) / suma_total)
        cx = float(np.sum(xx * lienzo) / suma_total)
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))
        lienzo_centrado = np.zeros_like(lienzo)
        for y in range(28):
            ny = y + shift_y
            if 0 <= ny < 28:
                for x in range(28):
                    nx = x + shift_x
                    if 0 <= nx < 28:
                        lienzo_centrado[ny, nx] = lienzo[y, x]
        return lienzo_centrado

    return lienzo


def preprocesar_imagen_externa(
    fuente: Path | str | bytes | BinaryIO,
    config: dict[str, Any] | None = None,
    centrar_digito: bool = False,
) -> ResultadoPreprocesamiento:
    """Preprocesa una imagen externa para inferencia en las redes densa y convolucional.

    Por defecto (`centrar_digito=False`) reproduce exactamente el procedimiento
    de `predecir_imagen_externa` del cuaderno original (`RED_DENSA_CONVOLUCIONAL.ipynb`)
    usando los parámetros registrados en `config_clasificacion.json`:
      1. Conversión a escala de grises (`L`).
      2. Redimensionamiento a `28 × 28` con `LANCZOS`.
      3. Inversión condicional solo si la media es mayor que `127.0` (fondo claro).
      4. Normalización a `[0, 1]` (`float32 / 255.0`), limpieza `< 0.2 -> 0.0` y
         realce `* 1.3` recortado a `[0, 1]`.

    Cuando `centrar_digito=True`, aplica un ajuste opcional validado que preserva
    la relación de aspecto y centra el dígito al estilo MNIST antes de la salida final.
    """
    cfg_pre = (config or {}).get("preprocesamiento_notebook_original", {})
    umbral_fondo = float(cfg_pre.get("umbral_limpieza_fondo", 0.2))
    factor_contraste = float(cfg_pre.get("factor_realce_contraste", 1.3))
    umbral_inversion = 127.0

    img_original = _abrir_imagen_segura(fuente)
    img_gray = _convertir_a_escala_grises(img_original)

    arr_gray_completo = np.asarray(img_gray, dtype=np.float32)
    if float(np.std(arr_gray_completo)) < 1.0:
        raise ValueError(
            "La imagen parece estar vacía o tener un color uniforme sin trazos reconocibles."
        )

    if not centrar_digito:
        # Procedimiento fiel a `predecir_imagen_externa` del cuaderno original
        img_resized = img_gray.resize(TAMANO_IMAGEN_MNIST, Image.Resampling.LANCZOS)
        datos = np.asarray(img_resized, dtype=np.float32)
        media_original = float(np.mean(datos))

        if media_original > umbral_inversion:
            img_processed = ImageOps.invert(img_resized)
            polaridad_invertida = True
        else:
            img_processed = img_resized
            polaridad_invertida = False

        img_array = np.asarray(img_processed, dtype=np.float32) / 255.0
        img_array = np.where(img_array < umbral_fondo, 0.0, img_array)
        img_array = np.clip(img_array * factor_contraste, 0.0, 1.0).astype(np.float32)
        modo_aplicado = "notebook_original"
    else:
        # Mejora opcional: polaridad evaluada con bordes + conservación de proporción + centrado
        bordes = np.concatenate(
            [
                arr_gray_completo[0, :],
                arr_gray_completo[-1, :],
                arr_gray_completo[:, 0],
                arr_gray_completo[:, -1],
            ]
        )
        media_bordes = float(np.mean(bordes))
        media_original = float(np.mean(arr_gray_completo))
        if media_bordes > umbral_inversion:
            img_processed = ImageOps.invert(img_gray)
            polaridad_invertida = True
        else:
            img_processed = img_gray
            polaridad_invertida = False

        arr_norm = np.asarray(img_processed, dtype=np.float32) / 255.0
        arr_norm = np.where(arr_norm < umbral_fondo, 0.0, arr_norm)
        arr_norm = np.clip(arr_norm * factor_contraste, 0.0, 1.0).astype(np.float32)
        img_array = _centrar_y_conservar_proporcion(arr_norm)
        modo_aplicado = "centrado_proporcional_mnist"

    if float(np.max(img_array)) <= 0.0 or int(np.count_nonzero(img_array > 0.05)) < 3:
        raise ValueError(
            "Tras el preprocesamiento no quedó contenido útil del dígito. "
            "Prueba con una imagen de mayor contraste entre el número y el fondo."
        )

    return ResultadoPreprocesamiento(
        imagen_original=img_original.convert("RGB"),
        imagen_28x28=img_array,
        tensor_denso=img_array.reshape(1, DIM_ENTRADA_DENSA),
        tensor_conv=img_array.reshape(1, *FORMA_ENTRADA_CONV),
        polaridad_invertida=polaridad_invertida,
        media_original=media_original,
        modo_aplicado=modo_aplicado,
    )


def predecir_digito(modelo: Any, tensor_entrada: np.ndarray) -> ResultadoPrediccion:
    """Ejecuta inferencia sin entrenamiento y devuelve el dígito y probabilidades Softmax."""
    salida = modelo(tensor_entrada, training=False).numpy()[0]
    probabilidades = np.asarray(salida, dtype=np.float32)
    digito = int(np.argmax(probabilidades))
    return ResultadoPrediccion(
        digito_predicho=digito,
        probabilidad_maxima=float(probabilidades[digito]),
        probabilidades=probabilidades,
    )

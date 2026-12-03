"""Utilidades compartidas, rutas del proyecto y gestión base de artefactos.

Este módulo centraliza las rutas locales de TAM Lab y define utilidades
reutilizables independientes de la interfaz gráfica. En esta primera etapa
no carga modelos pesados ni ejecuta entrenamientos.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

APP_DIR: Path = Path(__file__).resolve().parent.parent
REPO_ROOT: Path = APP_DIR.parent
NOTEBOOKS_DIR: Path = REPO_ROOT / "03_TRABAJO-CLASES"
MODELS_DIR: Path = APP_DIR / "models"
RESULTS_DIR: Path = APP_DIR / "results"
ASSETS_DIR: Path = APP_DIR / "assets"


@dataclass(frozen=True)
class ModuloAcademico:
    """Descripción estructurada de un módulo educativo de TAM Lab."""

    titulo: str
    cuaderno_origen: str
    descripcion: str
    objetivo: str
    enfoque_metodologico: tuple[str, ...]
    funcionalidades_pendientes: tuple[str, ...]
    subcarpeta_modelos: str


def listar_artefactos_disponibles(subcarpeta_modelos: str) -> list[Path]:
    """Lista los archivos de modelos disponibles en una subcarpeta sin cargarlos.

    Ignora archivos ocultos como `.gitkeep` para evitar falsos positivos.
    """
    directorio = MODELS_DIR / subcarpeta_modelos
    if not directorio.exists():
        return []
    return sorted(
        ruta
        for ruta in directorio.iterdir()
        if ruta.is_file() and not ruta.name.startswith(".")
    )

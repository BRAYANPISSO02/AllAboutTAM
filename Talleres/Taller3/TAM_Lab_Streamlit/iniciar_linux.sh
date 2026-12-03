#!/usr/bin/env bash
set -euo pipefail

# Ubicarse siempre en la carpeta donde reside este script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "================================================================"
echo "  TAM Lab — Laboratorio Interactivo de Aprendizaje de Máquina"
echo "================================================================"
echo ""

# 1. Buscar una instalación compatible de Python (preferencia: Python 3.12)
PYTHON_BIN=""
for candidato in python3.12 python3.11 python3.13 python3.10 python3; do
    if command -v "$candidato" >/dev/null 2>&1; then
        if "$candidato" -c "import sys, struct; assert (3, 10) <= sys.version_info[:2] <= (3, 13) and struct.calcsize('P') * 8 == 64" >/dev/null 2>&1; then
            PYTHON_BIN="$candidato"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo "[ERROR] No se encontró Python 3.10–3.13 de 64 bits (se recomienda Python 3.12)."
    echo "        Instala Python 3.12 y el módulo venv, por ejemplo en Ubuntu/Debian:"
    echo "          sudo apt update && sudo apt install -y python3.12 python3.12-venv"
    exit 1
fi

echo "[INFO] Python detectado: $("$PYTHON_BIN" --version) ($PYTHON_BIN)"

# 2. Crear entorno virtual si no existe
VENV_DIR="$SCRIPT_DIR/.venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
    echo "[INFO] Creando entorno virtual en .venv ..."
    if ! "$PYTHON_BIN" -m venv "$VENV_DIR"; then
        echo "[ERROR] No se pudo crear el entorno virtual (.venv)."
        echo "        En Ubuntu/Debian, instala el paquete venv correspondiente (p. ej. python3.12-venv)."
        exit 1
    fi
fi

VENV_PY="$VENV_DIR/bin/python"

# 3. Instalar o actualizar dependencias cuando falten o cambie requirements.txt
REQ_HASH="$("$VENV_PY" -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())")"
MARKER_FILE="$VENV_DIR/.tam_deps_sha256"
INSTALLED_HASH=""
if [ -f "$MARKER_FILE" ]; then
    INSTALLED_HASH="$(cat "$MARKER_FILE" || true)"
fi

if [ "$REQ_HASH" != "$INSTALLED_HASH" ]; then
    echo "[INFO] Instalando dependencias desde requirements.txt (puede tardar varios minutos la primera vez)..."
    if ! "$VENV_PY" -m pip install --upgrade pip; then
        echo "[ADVERTENCIA] No se pudo actualizar pip; continuando con la versión actual."
    fi
    if ! "$VENV_PY" -m pip install -r requirements.txt; then
        echo ""
        echo "[ERROR] Falló la instalación de dependencias."
        echo "        Verifica tu conexión a Internet y que estés usando Python 3.12 (64 bits)."
        exit 1
    fi
    echo "$REQ_HASH" > "$MARKER_FILE"
else
    echo "[INFO] Dependencias ya instaladas y actualizadas."
fi

# 4. Ejecutar Streamlit
echo ""
echo "[INFO] Iniciando TAM Lab en Streamlit..."
echo "       (Pulsa Ctrl+C en esta terminal para detener la aplicación)"
echo ""
exec "$VENV_PY" -m streamlit run app.py

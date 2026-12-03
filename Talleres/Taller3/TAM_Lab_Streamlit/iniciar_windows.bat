@echo off
setlocal EnableExtensions
chcp 65001 >nul

cd /d "%~dp0"

echo ================================================================
echo   TAM Lab — Laboratorio Interactivo de Aprendizaje de Maquina
echo ================================================================
echo.

set "PY_CMD="

REM 1. Buscar Python compatible (preferencia: Python 3.12 de 64 bits)
where py >nul 2>&1
if %ERRORLEVEL%==0 (
    for %%V in (3.12 3.11 3.13 3.10) do (
        if not defined PY_CMD (
            py -%%V -c "import sys, struct; assert (3, 10) <= sys.version_info[:2] <= (3, 13) and struct.calcsize('P') * 8 == 64" >nul 2>&1
            if not errorlevel 1 set "PY_CMD=py -%%V"
        )
    )
)

if not defined PY_CMD (
    where python >nul 2>&1
    if %ERRORLEVEL%==0 (
        python -c "import sys, struct; assert (3, 10) <= sys.version_info[:2] <= (3, 13) and struct.calcsize('P') * 8 == 64" >nul 2>&1
        if not errorlevel 1 set "PY_CMD=python"
    )
)

if not defined PY_CMD (
    echo [ERROR] No se encontro Python 3.10-3.13 de 64 bits ^(se recomienda Python 3.12^).
    echo         Descargalo desde https://www.python.org/downloads/
    echo         Asegurate de marcar "Add python.exe to PATH" durante la instalacion.
    echo.
    pause
    exit /b 1
)

for /f "delims=" %%I in ('%PY_CMD% --version') do echo [INFO] Python detectado: %%I

REM 2. Crear entorno virtual si no existe
set "VENV_DIR=%~dp0.venv"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo [INFO] Creando entorno virtual en .venv ...
    %PY_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] No se pudo crear el entorno virtual .venv.
        echo         Verifica permisos de escritura en esta carpeta y la instalacion de Python.
        echo.
        pause
        exit /b 1
    )
)

REM 3. Instalar dependencias si faltan o cambio requirements.txt
set "MARKER_FILE=%VENV_DIR%\.tam_deps_sha256"
for /f "delims=" %%H in ('"%VENV_PY%" -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('requirements.txt').read_bytes()).hexdigest())"') do set "REQ_HASH=%%H"
set "INSTALLED_HASH="
if exist "%MARKER_FILE%" (
    set /p INSTALLED_HASH=<"%MARKER_FILE%"
)

if not "%REQ_HASH%"=="%INSTALLED_HASH%" (
    echo [INFO] Instalando dependencias desde requirements.txt ^(puede tardar varios minutos la primera vez^)...
    "%VENV_PY%" -m pip install --upgrade pip >nul 2>&1
    "%VENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Fallo la instalacion de dependencias.
        echo         Verifica tu conexion a Internet y que estes usando Python 3.12 ^(64 bits^).
        echo.
        pause
        exit /b 1
    )
    >"%MARKER_FILE%" echo %REQ_HASH%
) else (
    echo [INFO] Dependencias ya instaladas y actualizadas.
)

REM 4. Ejecutar Streamlit
echo.
echo [INFO] Iniciando TAM Lab en Streamlit...
echo        ^(Cierra esta ventana o pulsa Ctrl+C para detener la aplicacion^)
echo.
"%VENV_PY%" -m streamlit run app.py
if errorlevel 1 (
    echo.
    echo [ERROR] Streamlit finalizo con un error. Revisa los mensajes anteriores.
    echo.
    pause
    exit /b 1
)

endlocal

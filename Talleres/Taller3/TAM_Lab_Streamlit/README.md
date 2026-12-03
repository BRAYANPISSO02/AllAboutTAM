# TAM Lab — Laboratorio Interactivo de Aprendizaje de Máquina (Versión Portable)

Aplicación educativa interactiva desarrollada en **Streamlit** para la asignatura **Teoría de Aprendizaje de Máquina (TAM 2026)**. Este paquete es autónomo e incluye todos los modelos preentrenados, datos y resultados necesarios para ejecutar las cinco pestañas sin descargar el repositorio completo.

---

## 1. Requisitos del sistema

- **Sistema operativo:** Windows 10/11 (64 bits) o Linux (x86_64).
- **Python recomendado:** **Python 3.12 (64 bits)** *(compatible también con Python 3.10, 3.11 y 3.13 de 64 bits)*.
- **Memoria RAM:** mínimo 4 GB (8 GB recomendados si se utiliza el Agente IA – RETIE con Ollama y múltiples libros).
- **Espacio en disco:** ~2 GB para el entorno virtual de Python y dependencias (adicionales ~2.3 GB si se descargan los modelos de Ollama).
- **Conexión a Internet:** requerida en el primer arranque para instalar las librerías de `requirements.txt` y descargar el conjunto de prueba MNIST (~11 MB, gestionado automáticamente por Keras).
- **Ollama (opcional):** requerido **únicamente** para la quinta pestaña (*Agente IA – RETIE*). Las primeras cuatro pestañas funcionan completamente sin Ollama.

---

## 2. Instalación y ejecución en Windows

1. Descomprime el archivo `TAM_Lab_Streamlit.zip` en una carpeta local (por ejemplo, `C:\TAM_Lab_Streamlit\`).
2. Asegúrate de tener instalado **Python 3.12 (64 bits)** desde [python.org/downloads](https://www.python.org/downloads/) marcando la opción **Add python.exe to PATH**.
3. Haz doble clic sobre **`iniciar_windows.bat`** (o ejecútalo desde el Símbolo del sistema / PowerShell dentro de la carpeta).
4. En el primer arranque, el script creará automáticamente el entorno virtual `.venv`, instalará las dependencias de `requirements.txt` y abrirá **TAM Lab** en el navegador (`http://localhost:8501`).

**Alternativa manual en PowerShell / CMD:**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

---

## 3. Instalación y ejecución en Linux

1. Descomprime `TAM_Lab_Streamlit.zip` y abre una terminal dentro de la carpeta `TAM_Lab_Streamlit`.
2. Asegúrate de tener Python 3.12 y soporte `venv` (en Ubuntu/Debian: `sudo apt update && sudo apt install -y python3.12 python3.12-venv`).
3. Ejecuta el script de inicio:

```bash
chmod +x iniciar_linux.sh
./iniciar_linux.sh
```

**Alternativa manual en terminal:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Una vez iniciado, abre en tu navegador la URL local que muestre Streamlit (por defecto `http://localhost:8501`).

---

## 4. Configuración opcional de Ollama (Pestaña 5: Agente IA – RETIE)

Las primeras cuatro pestañas (**RED DENSA**, **RED CONVOLUCIONAL**, **REGRESION** y **SERIES TEMPORALES**) funcionan **sin instalar Ollama**.

Si deseas utilizar también la quinta pestaña (**Agente IA – RETIE**):

1. Instala **Ollama** desde [ollama.com](https://ollama.com).
2. Abre una terminal, inicia el servidor (en Windows suele iniciar automáticamente en segundo plano) y descarga los dos modelos exactos requeridos:

```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

*(En Linux, si el servicio no está activo, ejecuta antes `ollama serve`.)*

3. En la pestaña **Agente IA – RETIE**, pulsa **Verificar**. Luego puedes **cargar simultáneamente o de forma incremental entre 1 y 4 libros oficiales del RETIE (Resolución 40117 de 2024, máx. 20 MB por archivo)** y pulsar **Procesar e indexar documentos**.
4. Cuando haya 2 o más libros activos, puedes elegir el alcance de cada consulta (*Todos los libros cargados* o *Seleccionar libro(s) específico(s)*), realizar consultas cruzadas entre libros y retirar libros individuales sin reprocesar los demás.
5. *(Opcional)* Si tu servidor Ollama corre en otra dirección o puerto, define la variable de entorno `OLLAMA_URL` antes de iniciar Streamlit (por ejemplo `export OLLAMA_URL="http://127.0.0.1:11434"`) o crea `.streamlit/secrets.toml` con `OLLAMA_URL = "http://..."`.

---

## 5. Descripción de las cinco pestañas

1. **RED DENSA:** clasificación de dígitos manuscritos (MNIST e imágenes externas PNG/JPG) mediante un perceptrón multicapa (MLP) preentrenado en CPU, con probabilidades Softmax y curvas reales de entrenamiento.
2. **RED CONVOLUCIONAL:** clasificación de dígitos mediante red neuronal convolucional (CNN) preentrenada, con comparación interactiva directa frente a la red densa sobre la misma imagen y métricas reales.
3. **REGRESION:** aproximación interactiva de una función lineal (una neurona) y una señal cosenoidal no lineal (red densa profunda), con predicción puntual, zoom, dispersión real vs. predicho y residuos.
4. **SERIES TEMPORALES:** predicción multihorizonte (100 muestras de entrada → 20 futuras) sobre una señal determinista y una señal compleja con tendencia, estacionalidad y ruido, comparando **DNN**, **RNN**, **LSTM**, **GRU** y **Persistencia** en modo directo y recursivo.
5. **Agente IA – RETIE:** agente documental con arquitectura **RAG multidocumento** (`ChromaDB` con colecciones independientes por libro y distancia coseno, `nomic-embed-text` de 768 dimensiones, `qwen2.5:3b` vía `Ollama`, caché de embeddings por `SHA-256`, `Top-K = 4` con recuperación adaptativa) y arnés de control extractivo para cargar y consultar simultáneamente hasta cuatro libros oficiales del RETIE (Resolución 40117 de 2024) con referencias explícitas `Libro X – Título, página Y` y abstención controlada.

---

## 6. Solución de errores frecuentes

- **"No se encontró Python 3.10–3.13 de 64 bits":** instala Python 3.12 (64 bits) desde `python.org`. En Windows, marca *Add python.exe to PATH*.
- **Error al crear `.venv` en Linux (`ensurepip` no disponible):** instala `python3.12-venv` (`sudo apt install -y python3.12-venv`).
- **Error instalando `tensorflow-cpu` en Windows:** verifica que tu Python sea de **64 bits** (`python -c "import struct; print(struct.calcsize('P')*8)"` debe imprimir `64`) y que tengas instalados los *Microsoft Visual C++ Redistributable (x64)*.
- **Puerto `8501` ocupado:** ejecuta manualmente `python -m streamlit run app.py --server.port 8502`.
- **"Sin conexión con Ollama" en la pestaña 5:** es normal si no instalaste Ollama. Las pestañas 1 a 4 siguen operando sin problemas; para activar la pestaña 5, sigue la sección 4.
- **Error cargando muestras MNIST en pestañas 1 o 2 sin Internet:** la primera ejecución descarga `mnist.npz` (~11 MB) automáticamente mediante Keras; una vez descargado queda en caché local.

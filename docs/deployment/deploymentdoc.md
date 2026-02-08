# Documentación de despliegue

Este documento describe el despliegue del **Prototipo de asistente virtual como apoyo al
proceso de aprendizaje en una asignatura de
Análisis y Visualización de Datos utilizando
Grandes Modelos de Lenguaje** basado en RAG (Retrieval-Augmented Generation) y LLMs locales vía Ollama, en coherencia con el proyecto y la metodología TDSP.

---

## 1. Infraestructura

### 1.1 Descripción del sistema

El sistema no se despliega como un servicio en la nube ni en contenedores en este proyecto; opera en **entorno local** en una única máquina donde se ejecutan:

- **Ollama**: servidor local de inferencia (embeddings y generación).
- **Aplicación Python**: pipeline RAG, GUIs (estudiante y evaluación) y scripts de preprocesamiento y evaluación.

No hay modelo “entrenado” propio: se usan modelos preentrenados servidos por Ollama (y opcionalmente API de OpenAI para el juez de evaluación).

### 1.2 Requisitos técnicos

| Requisito | Especificación |
|-----------|----------------|
| **Sistema operativo** | Windows, Linux o macOS |
| **Python** | 3.8 o superior |
| **Ollama** | Instalado y en ejecución (`ollama serve`). Descarga: https://ollama.ai |
| **Hardware (referencia del proyecto)** | CPU: AMD Ryzen 7 5800H (8 cores / 16 threads). GPU: NVIDIA GeForce RTX 3060 Laptop (6 GB VRAM). RAM: 64 GB. Ver `docs/OPTIMIZATION.md` para más detalle. |
| **Espacio en disco** | Suficiente para corpus, índice, store RAG (FAISS/docs) y modelos Ollama (varios GB según modelos). |

### 1.3 Dependencias de software

- **Modelos Ollama** (mínimo para uso básico):
  - `nomic-embed-text`: embeddings para recuperación semántica.
  - Al menos un modelo generativo, p. ej. `mistral-nemo:latest`:  
    `ollama pull nomic-embed-text` y `ollama pull mistral-nemo:latest`
- **Dependencias Python**: ver `requirements.txt` en la raíz del proyecto (numpy, pandas, pymupdf, faiss-cpu, scikit-learn, ollama, langchain-ollama, ragas, datasets, tqdm, matplotlib, seaborn, etc.).

### 1.4 Requisitos de seguridad

- **Ejecución local**: los datos del corpus y las consultas permanecen en la máquina; no se asume envío a servicios externos salvo que se configure explícitamente el juez con API de OpenAI.
- **OpenAI (opcional)**: si se usa un modelo OpenAI como juez para RAGAS/DAMR (p. ej. `openai/gpt-4.1-mini`), es necesario configurar la variable de entorno `OPENAI_API_KEY`. No incluir la clave en el código ni en archivos versionados. La configuración paso a paso se detalla en la sección **4.1 Configuración opcional: API de OpenAI como evaluador (juez)**.
- **Red**: Ollama escucha por defecto en `http://127.0.0.1:11434`; en entornos compartidos puede restringirse acceso de red según política local.

### 1.5 Diagrama de arquitectura

La arquitectura de alto nivel (corpus → ingesta → indexación → store RAG → recuperación → LLM → respuesta, y evaluación con RAGAS + LLM-as-a-Judge) se documenta en el trabajo final y en el diagrama del repositorio (capítulo de diseño). No se incluye aquí una imagen; se remite a la documentación del proyecto y al informe de modelo (`docs/modeling/model_report.md`).

---

## 2. Código y rutas de despliegue

### 2.1 Archivos principales

| Uso | Archivo o módulo |
|-----|-------------------|
| **Preprocesamiento (índice + store RAG)** | `scripts/preprocessing/main.py` |
| **GUI principal (estudiante)** | `scripts/run_gui.py` o `python -m avd_rag.gui.main_window` |
| **GUI de evaluación** | `scripts/run_evaluation_gui.py` |
| **Evaluación por línea de comandos** | `scripts/evaluation/main.py` |
| **Configuración de rutas** | `src/avd_rag/config/paths.py` |
| **Configuración de modelos y Ollama** | `src/avd_rag/config/models.py`, `src/avd_rag/config/runtime.py` |

### 2.2 Rutas de datos (paths)

Las rutas por defecto se definen en `src/avd_rag/config/paths.py`. Layout típico:

- `data/raw`: documentos fuente del corpus.
- `data/interim/prepared`, `data/interim/text_ready`: salidas de ingesta.
- `data/processed/index_corpus.csv`: índice maestro del corpus.
- `data/processed/rag_store`: store RAG (FAISS, `docs.json`, embeddings), versionado por modelo de embeddings.

La raíz del proyecto (`PROJECT_ROOT`) puede ajustarse en `paths.py` si se cambia de máquina o ubicación.

### 2.3 Variables de entorno

| Variable | Descripción | Valor por defecto (ejemplo) |
|----------|-------------|----------------------------|
| `AVD_RAG_EMBED_MODEL` | Modelo de embeddings (Ollama) | `nomic-embed-text` |
| `AVD_RAG_GEN_MODEL` | Modelo generativo por defecto | `mistral-nemo:latest` |
| `AVD_RAG_JUDGE_MODEL` | Modelo juez (DAMR/RAGAS) | `mistral-nemo:latest` o `openai/gpt-4.1-mini` si se usa API OpenAI |
| `AVD_RAG_OLLAMA_URL` | URL del servidor Ollama | `http://127.0.0.1:11434` |
| `AVD_RAG_OLLAMA_TIMEOUT` | Timeout (segundos) para Ollama | `600` |
| `AVD_RAG_TEMPERATURE` | Temperatura de generación | `0.2` |
| `AVD_RAG_TOP_P` | Top-p de generación | `0.9` |
| `AVD_RAG_MAX_TOKENS` | Máximo de tokens por respuesta | `1024` |
| `AVD_RAG_EMBED_BATCH` | Tamaño de lote para embeddings | `32` |
| `OPENAI_API_KEY` | Clave API de OpenAI (solo si se usa juez OpenAI) | — |

---

## 3. Instrucciones de instalación

1. **Clonar o copiar el repositorio** en la máquina donde se desplegará.
2. **Instalar Python 3.8+** y crear un entorno virtual (recomendado):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate  # Linux/macOS
   ```
3. **Instalar dependencias Python**:
   ```bash
   pip install -r requirements.txt
   ```
   O instalar el proyecto en modo editable:
   ```bash
   pip install -e .
   ```
4. **Instalar y arrancar Ollama** desde https://ollama.ai y descargar los modelos necesarios:
   ```bash
   ollama pull nomic-embed-text
   ollama pull mistral-nemo:latest
   ```
5. **Colocar el corpus** en `data/raw` (o ajustar rutas en `paths.py`) según lo descrito en `docs/data/`.
6. **(Opcional)** Si se usará el juez con OpenAI: definir `OPENAI_API_KEY` en el entorno antes de ejecutar la GUI de evaluación o los scripts que llamen al juez.

---

## 4. Instrucciones de configuración

1. **Rutas**: Revisar `src/avd_rag/config/paths.py` y, si aplica, cambiar `PROJECT_ROOT` (y rutas derivadas) a la ruta real del proyecto en la máquina.
2. **Modelos**: En `src/avd_rag/config/models.py` se definen los modelos por defecto y la lista de candidatos para la GUI; se pueden sobrescribir con las variables de entorno indicadas arriba.
3. **Ollama**: Asegurar que `ollama serve` esté en ejecución y que `AVD_RAG_OLLAMA_URL` apunte al host/puerto correctos.
4. **Paralelismo (evaluación masiva)**: Opcionalmente configurar `OLLAMA_NUM_PARALLEL` (p. ej. 4 u 8) en el entorno para limitar solicitudes concurrentes a Ollama; ver `docs/OPTIMIZATION.md`.

### 4.1 Configuración opcional: API de OpenAI como evaluador (juez)

Si se desea usar un modelo de OpenAI (p. ej. **GPT-4.1-mini** o **GPT-4o-mini**) como **juez** para las métricas RAGAS y para las dimensiones DAMR (LLM-as-a-Judge), en lugar de un modelo local vía Ollama, hay que integrar la API de OpenAI y configurar la clave de forma segura.

#### Requisitos previos

- **Cuenta en OpenAI** con acceso a la API (https://platform.openai.com).
- **Cliente Python de OpenAI**: el código usa la librería oficial `openai`. Si no está en `requirements.txt`, instálala antes de usar el juez con OpenAI:
  ```bash
  pip install openai
  ```

#### Obtener la clave API

1. Entra en https://platform.openai.com y inicia sesión.
2. Ve a **API keys** (https://platform.openai.com/api-keys) (o **Settings → API keys**).
3. Crea una nueva clave con **Create new secret key**.
4. Copia la clave y guárdala en un lugar seguro. **No la incluyas en el código ni en archivos que se suban al repositorio** (por ejemplo, no en `config/models.py` ni en un `.env` versionado).

#### Configurar la variable de entorno `OPENAI_API_KEY`

La aplicación lee la clave desde la variable de entorno `OPENAI_API_KEY`. Debe estar definida **antes** de ejecutar la GUI de evaluación o cualquier script que use el juez (RAGAS o DAMR con modelo OpenAI).

**Windows (PowerShell, sesión actual):**
```powershell
$env:OPENAI_API_KEY = "sk-proj-...tu-clave..."
```

**Windows (símbolo del sistema):**
```cmd
set OPENAI_API_KEY=sk-proj-...tu-clave...
```

**Linux / macOS (bash):**
```bash
export OPENAI_API_KEY="sk-proj-...tu-clave..."
```

**Persistir la variable (ejemplos):**

- **Windows**: Definir la variable en “Variables de entorno del sistema” o en el perfil de PowerShell (`$PROFILE`) si no quieres poner la clave en un archivo versionado.
- **Linux/macOS**: Añadir la línea `export OPENAI_API_KEY="..."` en `~/.bashrc`, `~/.zshrc` o en un archivo `.env` en la raíz del proyecto **solo si ese archivo está en `.gitignore`** y no se sube al repositorio. Si usas un `.env`, debes cargarlo antes de lanzar la aplicación (por ejemplo con `python-dotenv` o ejecutando `source .env` antes del comando).

**Importante:** No subas nunca la clave a control de versiones. Asegúrate de que `.env` (si lo usas para la clave) esté en `.gitignore`.

#### Seleccionar el modelo juez de OpenAI

Los modelos de OpenAI se identifican en el proyecto con el prefijo `openai/` seguido del nombre del modelo en la API:

| Valor en la aplicación | Modelo en la API de OpenAI |
|------------------------|----------------------------|
| `openai/gpt-4.1-mini`  | gpt-4.1-mini               |
| `openai/gpt-4o-mini`   | gpt-4o-mini                |

**Desde la GUI de evaluación:**

1. Ejecuta `python scripts/run_evaluation_gui.py`.
2. En la sección de configuración, localiza el desplegable **“Modelo juez (DAMR + RAGAS)”**.
3. Elige `openai/gpt-4.1-mini` o `openai/gpt-4o-mini` en la lista. Si no aparecen, puedes escribirlos manualmente en el combobox si la GUI lo permite.
4. Las evaluaciones (única o masiva) que usen RAGAS o DAMR utilizarán ese modelo como juez y llamarán a la API de OpenAI siempre que `OPENAI_API_KEY` esté definida.

**Por defecto al arrancar (sin abrir la GUI):**

Para que el juez por defecto sea un modelo de OpenAI en toda la aplicación, define la variable de entorno:

```bash
export AVD_RAG_JUDGE_MODEL=openai/gpt-4.1-mini
```

(así en Linux/macOS; en Windows usa `set` o la interfaz de variables de entorno). El valor por defecto en código es un modelo Ollama (`mistral-nemo:latest`); con `AVD_RAG_JUDGE_MODEL` lo sobrescribes.

**Evaluación por línea de comandos:**

Si el script `scripts/evaluation/main.py` acepta un parámetro para el modelo juez, pásale el mismo identificador, por ejemplo `openai/gpt-4.1-mini`. Si usa la variable de entorno `AVD_RAG_JUDGE_MODEL`, basta con tenerla definida junto con `OPENAI_API_KEY`.

#### Dónde se usa el juez OpenAI

- **RAGAS**: cálculo de métricas (p. ej. faithfulness, answer relevancy, context precision/recall) cuando el modelo juez configurado es `openai/...`.
- **DAMR (LLM-as-a-Judge)**: evaluación de las 6 dimensiones pedagógicas (revelación de respuesta, guía, acción concreta, coherencia, tono, humanidad) cuando el modelo juez seleccionado es `openai/...`.

Si en algún momento se elige un modelo Ollama como juez (p. ej. `mistral-nemo:latest`), las llamadas van a Ollama y **no** se usa la API de OpenAI ni la variable `OPENAI_API_KEY`.

#### Comprobar que la integración funciona

1. Define `OPENAI_API_KEY` en el entorno.
2. Arranca la GUI de evaluación y selecciona `openai/gpt-4.1-mini` (o `openai/gpt-4o-mini`) como modelo juez.
3. Lanza una evaluación única (una pregunta, un modelo). Si la clave es correcta y la API responde, deberías ver resultados RAGAS y/o DAMR sin el mensaje de error que indica que falta `OPENAI_API_KEY`.

Si aparece un error de autenticación o de cuota, revisa la clave en https://platform.openai.com y el uso/créditos de tu cuenta.

#### Resumen de buenas prácticas

- **Nunca** incluyas `OPENAI_API_KEY` en el código fuente ni en archivos versionados.
- Usa **variables de entorno** o un archivo **`.env` no versionado** (y cárgalo solo en tu máquina).
- Asegúrate de que **`.env`** (si lo usas para la clave) esté en **`.gitignore`**.
- La clave es **secreta**: no la compartas por chat, correo ni la pegues en issues o documentación pública.

---

## 5. Instrucciones de uso (despliegue operativo)

### 5.1 Construcción del índice y del store RAG (una vez o al actualizar corpus)

```bash
python scripts/preprocessing/main.py
```

Opciones útiles:

- `--skip-index`: no reconstruir el índice (usar el existente).
- `--skip-store`: no reconstruir el store (usar el existente).
- `--force-rebuild`: forzar reconstrucción completa.
- `--clean-index`: borrar store (FAISS, etc.) antes de reconstruir.
- `--chunk-chars 1200`, `--overlap-chars 200`, `--min-chunk-chars 200`, `--batch-size 32`: ajustar chunking y lote de embeddings.

### 5.2 Uso por parte del estudiante (GUI principal)

```bash
python scripts/run_gui.py
```

Desde la GUI se puede: elegir modelo generativo, perfil (auto, tutor, qa), top-k de chunks, hacer preguntas y ver respuestas con citas; opcionalmente solicitar evaluación con el juez.

### 5.3 Uso para evaluación e investigación (GUI de evaluación)

```bash
python scripts/run_evaluation_gui.py
```

Permite: evaluación única o masiva (CSV/JSON), métricas RAGAS y DAMR (6 dimensiones pedagógicas), comparación de modelos, visualizaciones (radar DAMR, RAGAS, etc.). El modelo juez se selecciona en la propia GUI (Ollama o OpenAI si está configurado).

### 5.4 Evaluación por línea de comandos

```bash
python scripts/evaluation/main.py --question "¿Qué es la correlación?" --model mistral-nemo:latest --profile tutor --use-judge
```

Opciones: `--profile` (tutor, qa), `--k`, `--use-judge`, `--no-ragas`, `--ground-truth`, etc.

---

## 6. Mantenimiento

- **Actualizar corpus**: colocar nuevos documentos en `data/raw` (o rutas configuradas) y volver a ejecutar `scripts/preprocessing/main.py` (con o sin `--force-rebuild` según convenga).
- **Cambiar de modelo de embeddings**: implica reconstruir el store (el store se versiona por modelo en `rag_store`); ejecutar preprocesamiento con el nuevo modelo configurado (`AVD_RAG_EMBED_MODEL`).
- **Logs**: revisar salida estándar y, si existe, el directorio o archivo de logs configurado en el proyecto para diagnóstico de fallos de Ollama, timeouts o errores del juez.
- **Rendimiento**: para evaluación masiva y uso de workers paralelos, seguir las recomendaciones de `docs/OPTIMIZATION.md` (número de workers, `OLLAMA_NUM_PARALLEL`, uso de GPU).

---

## 7. Referencias

- README del proyecto (`README.md`) para resumen de comandos y perfiles.
- `docs/OPTIMIZATION.md` para paralelización, GPU y benchmarks.
- `docs/modeling/model_report.md` para descripción del modelo y evaluación (RAGAS y DAMR).

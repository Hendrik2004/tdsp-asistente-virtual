# Asistente Virtual Educativo - RAG

Prototipo de asistente virtual como apoyo al proceso de aprendizaje en una asignatura de análisis y visualización de datos, utilizando grandes modelos de lenguaje
## Descripción

Este proyecto implementa un sistema de asistencia educativa que combina:
- **RAG (Retrieval-Augmented Generation)**: Recuperación semántica de contexto desde un corpus curricular
- **LLMs locales (Ollama)**: Generación de respuestas pedagógicas con uso automático de GPU
- **Evaluación automática**: RAGAS y LLM-as-a-Judge para métricas pedagógicas
- **Procesamiento paralelo**: Evaluación hasta 8x más rápida con multi-threading
- **Interfaz gráfica**: GUI interactiva para estudiantes y evaluación avanzada

## Estructura del Proyecto

* `src/avd_rag/`: Código fuente principal
  * `config/`: Configuración (paths, models, runtime)
  * `ingestion/`: Ingesta y procesamiento de documentos
  * `indexing/`: Chunking e indexación semántica
  * `rag/`: Pipeline RAG (retrieval + generation)
  * `evaluation/`: Evaluación con RAGAS y LLM-as-a-Judge
  * `llm_clients/`: Clientes para Ollama
  * `gui/`: Interfaz gráfica
  * `utils/`: Utilidades (IO, logging)
* `docs/`: Documentación del proyecto (TDSP)
* `scripts/`: Scripts ejecutables
  * `data_acquisition/`: Adquisición de datos
  * `preprocessing/`: Preprocesamiento e indexación
  * `evaluation/`: Evaluación del sistema
  * `run_gui.py`: Ejecutar interfaz gráfica
* `data/`: Corpus de documentos académicos
* `requirements.txt`: Dependencias del proyecto
* `pyproject.toml`: Configuración del proyecto Python

## Instalación

### Requisitos previos

1. **Python 3.8+**
2. **Ollama** instalado y corriendo:
   ```bash
   # Descargar desde https://ollama.ai
   # Asegurarse de que ollama serve esté corriendo
   ```

3. **Modelos de Ollama** necesarios:
   ```bash
   ollama pull nomic-embed-text      # Modelo de embeddings
   ollama pull mistral-nemo:latest   # Modelo generativo seleccionado
   ```

### Instalación de dependencias

```bash
pip install -r requirements.txt
```

O usando el proyecto como paquete:

```bash
pip install -e .
```

## Uso

### 1. Preprocesamiento (Construir índice y store)

Primero, se debe construir el índice del corpus y el vector store:

```bash
python scripts/preprocessing/main.py
```

Opciones:
- `--skip-index`: Saltar construcción de índice
- `--skip-store`: Saltar construcción de store
- `--force-rebuild`: Forzar rebuild completo
- `--chunk-chars 1200`: Tamaño de chunks
- `--overlap-chars 200`: Solapamiento entre chunks

### 2. Interfaz Gráfica

#### GUI Principal (Usuario Final)

Para usar la interfaz gráfica interactiva:

```bash
python scripts/run_gui.py
```

O directamente:

```bash
python -m avd_rag.gui.main_window
```

La GUI permite:
- Seleccionar modelo generativo
- Elegir perfil (auto, tutor, qa)
- Ajustar número de chunks (top-k)
- Hacer preguntas y recibir respuestas contextualizadas
- Ver métricas DAMR en tiempo real

#### GUI de Evaluación (Investigación y Comparación)

Para evaluación avanzada y comparación de modelos:

```bash
python scripts/run_evaluation_gui.py
```

Esta GUI incluye:
- **Evaluación única**: Evaluar una pregunta con múltiples modelos simultáneamente
- **Métricas RAGAS**: Faithfulness, Answer Relevancy, Context Precision, Context Recall
- **Métricas DAMR**: 6 dimensiones de evaluación pedagógica (Revealing Answer, Providing Guidance, Actionability, Coherence, Tutor Tone, Human Likeness); la fundamentación en el contexto se evalúa con RAGAS (Faithfulness)
- **Ground Truth**: Soporte para respuestas esperadas
- **Evaluación masiva**: Cargar archivo CSV/JSON con múltiples preguntas
- **Comparación de modelos**: Tabla comparativa con todas las métricas
- **Visualizaciones avanzadas**:
  - **Gráfica RAGAS**: Promedio de 4 métricas por modelo
  - **Gráfica DAMR (Score)**: Score total promedio por modelo
  - **Comparar Modelos**: RAGAS, DAMR y tiempo en 3 subgráficas
  - **Dimensiones DAMR**: 6 subgráficas mostrando % de acierto en cada dimensión por modelo
  - **Radar DAMR**: Gráfica de radar comparando hasta 5 modelos en las 6 dimensiones DAMR
  - **Dashboard Completo**: Vista integral con tabla de resumen, gráficas de RAGAS, DAMR, tiempos, distribución de scores, y top/bottom dimensiones
  - **Velocímetro RAG (RAGAS)**: Gauge mostrando la precisión global del sistema RAG + 4 mini-gauges para cada métrica RAGAS
  - **Velocímetros DAMR por Modelo**: Hasta 6 gauges mostrando el score DAMR promedio de cada modelo evaluado

Formato del archivo de preguntas (CSV):
```csv
question,ground_truth
¿Qué es Python?,Python es un lenguaje de programación...
¿Cómo se define una función?,Una función se define con def...
```

O JSON:
```json
[
  {
    "question": "¿Qué es Python?",
    "ground_truth": "Python es un lenguaje..."
  }
]
```

**Procesamiento Paralelo:**  
La GUI incluye procesamiento paralelo con speedup de 2-8x. Ver [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md) para detalles completos.

### 3. Evaluación

Para evaluar una pregunta específica:

```bash
python scripts/evaluation/main.py \
    --question "¿Qué es la correlación?" \
    --model mistral-nemo:latest \
    --profile tutor \
    --use-judge
```

Opciones:
- `--question`: Pregunta a evaluar
- `--model`: Modelo a usar
- `--profile`: Perfil (tutor, qa)
- `--k 6`: Número de chunks
- `--use-judge`: Activar LLM-as-a-Judge
- `--no-ragas`: Desactivar métricas RAGAS
- `--ground-truth`: Respuesta esperada (opcional)

### 4. Uso programático

```python
from avd_rag.rag import rag_query

result = rag_query(
    query="¿Qué es la correlación?",
    model="mistral-nemo:latest",
    k=6,
    profile="tutor"
)

print(result["styled_answer"])
```

## Configuración

### Variables de entorno

Se puede configurar el sistema mediante variables de entorno:

```bash
# Modelos
export AVD_RAG_EMBED_MODEL="nomic-embed-text"
export AVD_RAG_GEN_MODEL="mistral-nemo:latest"
export AVD_RAG_JUDGE_MODEL="mistral-nemo:latest"

# Ollama
export AVD_RAG_OLLAMA_URL="http://127.0.0.1:11434"
export AVD_RAG_OLLAMA_TIMEOUT="120"

# Generación
export AVD_RAG_TEMPERATURE="0.2"
export AVD_RAG_TOP_P="0.9"
export AVD_RAG_MAX_TOKENS="1024"
```

### Archivo de configuración

Los parámetros también se pueden ajustar en:
- `src/avd_rag/config/models.py`: Modelos y runtime
- `src/avd_rag/config/runtime.py`: Parámetros de chunking y retrieval
- `src/avd_rag/config/paths.py`: Rutas del proyecto

## Características

### Perfiles de respuesta

- **tutor**: Modo pedagógico, guía sin revelar respuestas completas
- **qa**: Respuestas directas basadas en contexto
- **auto**: Detección automática del perfil según la pregunta

### Evaluación

- **RAGAS**: Métricas cuantitativas (faithfulness, answer_relevancy, context_precision, context_recall); cubre la fundamentación en el contexto
- **LLM-as-a-Judge (DAMR)**: Evaluación en 6 dimensiones pedagógicas (revelación de respuesta, guía, acción concreta, coherencia, tono del tutor, humanidad). No incluye groundedness (RAGAS) ni identificación/localización de errores (pensadas para ejercicios matemáticos)

## Documentación

Ver `docs/` para documentación completa del proyecto siguiendo TDSP:
- `business_understanding/project_charter.md`: Charter del proyecto
- `data/data_summary.md`: Resumen de datos
- `modeling/model_report.md`: Reporte del modelo
- `deployment/deploymentdoc.md`: Documentación de despliegue

## Licencia

Este proyecto es parte del "Programa de Formación en Machine Learning y Data Science" de la Universidad Nacional de Colombia.

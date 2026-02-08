# Definición de los datos

## Origen de los datos

Los datos utilizados en este proyecto corresponden a un corpus curricular académico asociado a una asignatura de Análisis y Visualización de datos.

Las fuentes de datos incluyen:

- Material oficial de una asignatura Análisis y Visualización de Datos:
  - Notas de clase en formato PDF.
  - Guías y talleres en formato PDF y TXT.
  - Scripts y ejemplos en Python utilizados durante el curso.
- Transcripciones de sesiones sincrónicas del curso.
- Material complementario recomendado por el docente.

Los datos fueron obtenidos directamente desde repositorios locales del curso y organizadas semana a semana, manteniendo la estructura original del curso, sin intervención de fuentes externas automatizadas ni APIs públicas.

---

## Especificación de los scripts para la carga de datos

La carga y procesamiento de los datos se realiza mediante un script en Python que implementa las siguientes funcionalidades:

- Recorrido recursivo de la estructura de carpetas de origen.
- Identificación de archivos según su tipo (PDF, TXT, PY).
- Extracción de texto desde documentos PDF utilizando **PyMuPDF**, con fallback a **pdfminer.six**.
- Extracción de tablas desde PDFs mediante **Camelot**, cuando está disponible.
- Conversión de archivos a formatos TXT y Markdown.
- Generación de metadatos por archivo procesado.
- Construcción de un índice global del corpus.

Los scripts involucrados son los del módulo de adquisición de datos (`scripts/data_acquisition/`) y el de preprocesamiento e indexación (`scripts/preprocessing/main.py`), que construye el índice del corpus y el store RAG (chunking, embeddings, FAISS o sklearn). Todo se ejecuta de forma local en el entorno de desarrollo.

---

## Referencias a rutas o bases de datos origen y destino

Las rutas se definen en `src/avd_rag/config/paths.py`. La raíz del proyecto (`PROJECT_ROOT`) puede ajustarse si se cambia de máquina o ubicación.

### Rutas de origen de datos

- **Ruta raíz de origen (corpus en bruto)**: `data/raw` (respecto a la raíz del proyecto).
  - En la configuración por defecto: `C:\tdsp_Asistente_Virtual\data\raw`.
  - Contiene las carpetas por semana (SEMANA 0, SEMANA I, …, SEMANA VI) con documentos fuente: PDF, TXT, notebooks, transcripciones (SRT, VTT), etc.

### Rutas intermedias (salidas de ingesta)

- **Preparados**: `data/interim/prepared`
- **Texto listo para chunking**: `data/interim/text_ready`
- **Manifiesto de ingestión**: `data/interim/manifest.jsonl`

### Rutas de destino (procesados)

- **Índice maestro del corpus**: `data/processed/index_corpus.csv`
- **Store RAG (índice vectorial + chunks + metadatos)**: `data/processed/rag_store/`
  - Dentro de `rag_store` se generan, entre otros, los archivos del índice vectorial (FAISS o sklearn), `docs.json` (chunks con metadatos) y representaciones de embeddings. El store se versiona por modelo de embeddings (p. ej. `nomic-embed-text`).

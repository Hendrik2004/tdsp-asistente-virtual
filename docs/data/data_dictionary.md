# Diccionario de datos

Este diccionario describe las estructuras de datos utilizadas en el proyecto **Prototipo de asistente virtual como apoyo al proceso de aprendizaje en una asignatura de Análisis y Visualización de Datos** (RAG + LLMs). Las rutas por defecto se definen en `src/avd_rag/config/paths.py`.

## Base de datos 1: Índice global del corpus (`index_corpus.csv`)

Esta base de datos corresponde al índice maestro del corpus académico utilizado por el sistema RAG.  
Cada fila representa un documento procesado (PDF, TXT o código Python) y sus rutas asociadas en el sistema de almacenamiento del proyecto.

Este índice se utiliza para:
- Trazabilidad entre documentos originales y versiones procesadas.
- Auditoría del corpus.
- Soporte a procesos de chunking, embeddings e indexación semántica.
- Evaluación de fundamentación en fuentes (vía RAGAS) y citación de fuentes; dimensiones pedagógicas vía DAMR (6 dimensiones).

#### ¿Por qué el `doc_id` es un código largo como `d688469508ce5bf046efe7881e32ea0ef2ef6423`?

El `doc_id` no es un número de fila ni un nombre legible: es un **identificador único** calculado a partir del archivo. El sistema toma la ruta absoluta del archivo, su tamaño en bytes y su fecha de modificación, los concatena en una sola cadena y aplica una función hash (SHA-1) que produce ese código de 40 caracteres en hexadecimal. Así, cada documento tiene un ID estable y distinto: el mismo archivo siempre da el mismo `doc_id`, y si el archivo cambia (se edita o se mueve), el ID cambia. De esta forma se evitan duplicados y se puede saber qué documentos hay que volver a procesar cuando se actualiza el corpus. La función que lo calcula está en `src/avd_rag/ingestion/manifest.py` (`make_doc_id`).

### Estructura de la base de datos

| Variable | Descripción | Tipo de dato | Rango / Valores posibles | Fuente de datos |
|--------|-------------|--------------|--------------------------|-----------------|
| `doc_id` | Identificador único del documento (hash SHA-1 de ruta + tamaño + fecha de modificación) | Texto (string) | 40 caracteres hexadecimales | Función `make_doc_id` en ingesta |
| `kind` | Tipo de documento procesado | Categórico (string) | `pdf`, `txt_ready`, `code_py`, `ipynb`, etc. | Script de ingestión de datos |
| `source` | Ruta absoluta del archivo original en el sistema | Texto (string) | Ruta de archivo local | Sistema de archivos del curso |
| `out_txt` | Ruta del archivo de texto plano generado | Texto (string) | Ruta válida o vacío | Proceso de extracción y normalización |
| `out_md` | Ruta del archivo Markdown generado | Texto (string) | Ruta válida o `NaN` | Proceso de conversión a Markdown |
| `out_pdf` | Ruta del PDF copiado para trazabilidad | Texto (string) | Ruta válida o `NaN` | Copia del archivo original |
| `tables_csv_count` | Número de tablas extraídas desde el PDF | Numérico (float) | ≥ 0 o `NaN` | Proceso de extracción con Camelot |

#### Descripción de las variables

- **doc_id**: Identificador único y estable del documento. Se obtiene aplicando SHA-1 a la ruta absoluta del archivo, su tamaño y su fecha de modificación; por eso tiene forma de código hexadecimal (ej. `d688469508ce5bf046efe7881e32ea0ef2ef6423`). Se usa para enlazar cada fila del índice con sus chunks en el store RAG.
- **kind**: Indica el tipo de contenido académico del documento.
- **source**: Permite rastrear el documento hasta su ubicación original.
- **out_txt**: Versión textual utilizada como insumo para embeddings y chunking.
- **out_md**: Versión Markdown utilizada para trazabilidad y visualización.
- **out_pdf**: Copia local del PDF original cuando aplica.
- **tables_csv_count**: Métrica auxiliar para cuantificar contenido tabular extraído.

#### Referencias académicas que respaldan el diseño del índice

La creación de un índice maestro del corpus y la posterior indexación de fragmentos (chunks) como vectores densos para recuperación semántica están respaldadas por la literatura sobre RAG y recuperación de pasajes. Lewis et al. (2020) introducen la arquitectura RAG y definen la “memoria no paramétrica” como un **índice denso** sobre un corpus (p. ej. Wikipedia), accedido mediante un recuperador neuronal; el índice permite consultar evidencia explícita y actualizable sin reentrenar el modelo generativo. Karpukhin et al. (2020) formalizan la **recuperación densa de pasajes** (DPR): los pasajes del corpus se codifican con un codificador de pasajes y se indexan como vectores; las consultas se codifican en el mismo espacio y la relevancia se calcula por similitud (producto escalar), superando a métodos dispersos como BM25. La **segmentación del documento** (chunking) antes de indexar es un paso crítico del pipeline RAG: la forma en que se dividen los documentos afecta directamente la calidad de la recuperación y, por tanto, de la generación; trabajos recientes muestran que la segmentación importa tanto como la estrategia de recuperación (Wang et al., 2025). La evaluación de la calidad del pipeline (recuperación y generación) puede realizarse con marcos como RAGAS, que incluyen métricas de precisión y cobertura del contexto indexado (Es et al., 2023). En conjunto, estas referencias justifican el diseño adoptado: índice de documentos (maestro) → chunking → embeddings → índice vectorial (FAISS o equivalente) → recuperación por similitud.

**Referencias (APA 7):**

Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *RAGAS: Automated evaluation of retrieval augmented generation*. arXiv. https://arxiv.org/abs/2309.15217

Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W.-t. (2020). *Dense passage retrieval for open-domain question answering*. In B. Webber, T. Cohn, Y. He, & Y. Liu (Eds.), *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 6769–6781). Association for Computational Linguistics. https://arxiv.org/abs/2004.04906

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). *Retrieval-augmented generation for knowledge-intensive NLP tasks*. In H. Larochelle et al. (Eds.), *Advances in neural information processing systems* (Vol. 33, pp. 9459–9474). Curran Associates, Inc. https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html

Wang, Z., Gao, C., Xiao, C., Huang, Y., Si, S., Luo, K., Bai, Y., Li, W., Duan, T., Lv, C., Lu, G., Chen, G., Qi, F., & Sun, M. (2025). *Document segmentation matters for retrieval-augmented generation*. In *Findings of the Association for Computational Linguistics: ACL 2025*. Association for Computational Linguistics. https://aclanthology.org/2025.findings-acl.422/

---

## Base de datos 2: Documentos y chunks del vector store (`docs.json`)

Esta base de datos corresponde al **conjunto de documentos segmentados (chunks)** que alimentan el sistema RAG.  
Es la base semántica sobre la cual se construyen los embeddings y el índice vectorial.

Cada registro representa un **fragmento de texto académico** asociado a un documento fuente.

### Estructura de la base de datos

| Variable | Descripción | Tipo de dato | Rango / Valores posibles | Fuente de datos |
|--------|-------------|--------------|--------------------------|-----------------|
| `title` | Título lógico del documento original | Texto (string) | Texto libre | Metadatos del archivo |
| `source` | Ruta del documento original | Texto (string) | Ruta válida | Sistema de archivos |
| `path` | Ruta del archivo procesado | Texto (string) | Ruta válida | Corpus preparado |
| `chunk_id` | Identificador del fragmento dentro del documento | Entero | ≥ 0 | Proceso de segmentación |
| `text` | Texto del fragmento (chunk) | Texto (string) | Texto académico | Extracción y chunking |

#### Descripción de las variables

- **title**: Identifica conceptualmente el contenido del fragmento.
- **source**: Permite rastrear el chunk al documento original.
- **path**: Ruta del archivo procesado del cual proviene el chunk.
- **chunk_id**: Posición relativa del fragmento dentro del documento.
- **text**: Contenido textual utilizado para generación de embeddings y recuperación semántica.

---

## Base de datos 3: Metadatos del vector store (`meta.json`)

Esta base contiene información técnica sobre el almacenamiento vectorial utilizado por el sistema RAG.

| Variable | Descripción | Tipo de dato | Valores posibles | Fuente de datos |
|--------|-------------|--------------|------------------|-----------------|
| `embed_model` | Modelo de embeddings utilizado | Texto (string) | `nomic-embed-text` | Configuración del sistema |
| `total_chunks` | Número total de chunks indexados | Entero | > 0 | Conteo automático |
| `backend` | Motor de indexación vectorial | Texto (string) | `faiss_hnsw`, `sklearn` | Proceso de indexación |
| `metric` | Métrica de similitud | Texto (string) | `ip`, `l2`, `cosine` | Configuración del índice |

---

## Observaciones generales

- Las bases de datos no contienen información personal ni sensible.
- Todo el almacenamiento es local y controlado por el investigador.
- El diseño favorece la explicabilidad, trazabilidad y evaluación pedagógica del asistente virtual.
- Estas estructuras permiten evaluar fundamentación (RAGAS), coherencia y alineación con el material oficial (DAMR: 6 dimensiones pedagógicas).


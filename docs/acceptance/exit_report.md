# Informe de salida

Este informe cierra la fase de aceptación del **Prototipo de asistente virtual como apoyo al proceso de aprendizaje en una asignatura de Análisis y Visualización de Datos, utilizando Grandes Modelos de Lenguaje**, desarrollado con arquitectura RAG (Retrieval-Augmented Generation) y metodología TDSP.

---

## Resumen ejecutivo

Se completó el diseño, implementación y evaluación de un prototipo de asistente virtual educativo que combina recuperación semántica sobre un corpus curricular (FAISS, embeddings *nomic-embed-text*) y generación de respuestas con LLMs locales vía Ollama. El sistema ofrece perfiles de interacción (tutor, qa, auto) y se evalúa mediante RAGAS (calidad factual del pipeline) y DAMR en seis dimensiones pedagógicas (LLM-as-a-Judge). Los entregables incluyen pipeline RAG operativo, GUIs para uso estudiantil y para evaluación avanzada, documentación de datos, modelo, despliegue y optimización, y un informe de aceptación que consolida resultados y lecciones aprendidas.

---

## Resultados del proyecto

### Entregables por etapa

- **Comprensión del negocio y datos**
  - Corpus curricular de la asignatura (notas de clase, guías, transcripciones, material complementario) organizado por semanas.
  - Definición y diccionario de datos (`docs/data/`), rutas y flujo de ingesta → índice → store RAG documentados.

- **Modelado y evaluación**
  - Arquitectura RAG: ingesta, chunking, indexación semántica (FAISS o scikit-learn), recuperación *top-k*, generación con Ollama y perfiles (tutor, qa, auto).
  - Evaluación automática: RAGAS (Faithfulness, Answer Relevancy, Context Precision/Recall) para calidad factual; DAMR en seis dimensiones pedagógicas (revelación de respuesta, guía, acción concreta, coherencia, tono del tutor, humanidad) vía LLM-as-a-Judge. La fundamentación en las fuentes se mide con RAGAS, no como dimensión DAMR; no se consideran identificación ni localización de errores (reservadas a escenarios de remediación matemática o revisión de ejercicios).
  - Reporte del modelo (`docs/modeling/model_report.md`) y resultados de evaluación (tablas, visualizaciones, benchmarks) documentados en el trabajo final.

- **Despliegue y operación**
  - Despliegue local documentado (`docs/deployment/deploymentdoc.md`): instalación, configuración, variables de entorno, uso de GUIs y scripts, y configuración opcional de la API de OpenAI como juez.
  - Guía de optimización y paralelización (`docs/OPTIMIZATION.md`): procesamiento paralelo, número de workers, uso de GPU con Ollama, sistema de referencia del proyecto y referencias APA.

### Evaluación del prototipo

- El modelo “final” es la **configuración RAG en uso**: corpus + chunking + embeddings + recuperación + generación por perfil. No hay un modelo supervisado entrenado; el comportamiento se evalúa con RAGAS y DAMR sobre respuestas generadas.
- Comparación entre modelos generativos (varios LLMs vía Ollama y, opcionalmente, juez OpenAI): se dispone de métricas por modelo (scores DAMR, RAGAS, tiempos) y recomendaciones de uso según perfil (tutor vs qa).
- Los resultados son relevantes para el objetivo pedagógico: identificar qué modelos y configuraciones ofrecen mejor alineación con guía socrática, no revelación de respuestas directas cuando no corresponde, y calidad factual anclada al contexto.

### Relevancia para el objetivo del proyecto

- El prototipo permite probar en condiciones reales (corpus de la asignatura, preguntas de estudiantes) si un asistente RAG + LLM puede apoyar el aprendizaje sin sustituir el razonamiento del estudiante.
- La evaluación con RAGAS y DAMR ofrece una base cuantitativa y cualitativa para iterar sobre prompts, chunking, top-k y selección de modelo, en línea con la literatura sobre asistentes educativos y evaluación de pipelines RAG.

---

## Lecciones aprendidas

### Datos y corpus

- La calidad del corpus y la granularidad del chunking impactan directamente la recuperación y, por tanto, la fundamentación de las respuestas (RAGAS). Ajustes en tamaño de chunk, solapamiento y filtrado de *boilerplate* mejoraron métricas de contexto.
- Mantener trazabilidad documento → chunk → embedding facilita la depuración y la explicabilidad ante el usuario (citas [n] en las respuestas).

### Modelado y evaluación

- Separar claramente **calidad factual** (RAGAS, Faithfulness) de **calidad pedagógica** (DAMR) evita redundancia y permite interpretar mejor los resultados. Incluir groundedness en DAMR habría duplicado lo que RAGAS ya mide.
- Reducir las dimensiones DAMR a seis (excluyendo identificación y localización de errores) fue adecuado para consultas conceptuales sobre el material del curso, no para escenarios de revisión de ejercicios o remediación matemática.
- El juez LLM (Ollama o OpenAI) introduce variabilidad; usar temperatura 0 y prompts estructurados (JSON) mejora la consistencia. Documentar el uso opcional de OpenAI (API key, modelo) permite reproducibilidad y comparación con jueces locales.

### Implementación y despliegue

- El paralelismo en evaluación masiva (varios workers) tiene rendimientos decrecientes más allá de un cierto punto por contención en Ollama; documentar esto con rigor (observación empírica, referencias) ayuda a configurar entornos de evaluación.
- Definir todas las rutas y variables de entorno en un solo lugar (`paths.py`, `models.py`, documentación de despliegue) reduce errores al cambiar de máquina o de entorno.
- Incluir en la documentación la configuración opcional de la API de OpenAI (obtención de clave, variable de entorno, selección del modelo juez) permite que cualquier persona con acceso a la API pueda reproducir la evaluación con el mismo juez.

### Recomendaciones para proyectos similares

- Establecer desde el inicio qué dimensiones de evaluación son aplicables al dominio (pedagógico vs factual, preguntas conceptuales vs ejercicios) para no sobrecargar la rúbrica ni mezclar métricas.
- Documentar el “sistema de referencia” (hardware, modelos, versiones) en guías de optimización para que los benchmarks sean interpretables.
- Mantener alineados documento de datos, reporte del modelo, despliegue y aceptación con el mismo nombre del proyecto y las mismas decisiones de diseño (perfiles, dimensiones DAMR, uso de RAGAS).

---

## Impacto del proyecto

- **Impacto esperado**: el prototipo sirve como base para experimentar con asistentes virtuales en la asignatura de Análisis y Visualización de Datos y para discutir con docentes y estudiantes el valor y las limitaciones de RAG + LLM en contextos educativos.
- **Áreas de mejora**: ampliación del ground truth para RAGAS, evaluación con usuarios reales, refinamiento de la detección automática de perfil (auto), y posibles extensiones (streaming, caché, modelos adicionales).
- **Oportunidades futuras**: integración en plataformas de aprendizaje, A/B testing de perfiles, y réplica del esquema de evaluación (RAGAS + DAMR) en otras asignaturas o dominios.

---

## Conclusiones

- Se entregó un prototipo funcional de asistente virtual RAG para la asignatura de Análisis y Visualización de Datos, con perfiles tutor, qa y auto, evaluación mediante RAGAS y DAMR (seis dimensiones pedagógicas), y documentación de datos, modelo, despliegue y optimización.
- La evaluación automática (RAGAS + LLM-as-a-Judge) permite comparar modelos y configuraciones de forma reproducible y alineada con criterios pedagógicos y factuales definidos en el proyecto.
- Las lecciones aprendidas y la documentación generada (incluida la configuración opcional de OpenAI como juez) constituyen una base sólida para iteraciones futuras y para proyectos similares en educación con LLMs y RAG.

---

## Agradecimientos

- A la dirección del proyecto y al equipo académico por el apoyo y el contexto de la asignatura.

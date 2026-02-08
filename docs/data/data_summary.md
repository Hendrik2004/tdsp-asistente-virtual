# Reporte de Datos

Este documento presenta el resumen y análisis exploratorio de los datos utilizados en el proyecto **Prototipo de asistente virtual como apoyo al proceso de aprendizaje en una asignatura de Análisis y Visualización de Datos, utilizando Grandes Modelos de Lenguaje** (arquitectura RAG), siguiendo la estructura y lineamientos de la metodología **Team Data Science Process (TDSP)**.

---

## 1. Resumen general de los datos

El conjunto de datos analizado corresponde a un **corpus curricular** diseñado para apoyar el desarrollo de un asistente virtual con enfoque pedagógico. Dicho corpus está compuesto por materiales oficiales y complementarios de la asignatura *Análisis y Visualización de Datos*, organizados por semanas académicas.

### 1.1 Estructura general

Los datos se encuentran almacenados en el directorio `data` del proyecto. La ruta absoluta por defecto es `C:\tdsp_Asistente_Virtual\data` (configurable en `src/avd_rag/config/paths.py`).

La estructura del directorio está organizada por semanas de clase:

- SEMANA 0  
- SEMANA I  
- SEMANA II  
- SEMANA III  
- SEMANA IV  
- SEMANA V  
- SEMANA VI  

Cada carpeta contiene documentos asociados a los contenidos de la semana correspondiente, tales como:

- Notas de clase en formato PDF  
- Guías y documentos de apoyo  
- Material institucional (por ejemplo, documentos oficiales de la Universidad Nacional de Colombia)

### 1.2 Tipo y volumen de datos

A partir del proceso de ingesta y preparación de datos se obtuvo:

- Un conjunto de documentos académicos en formato PDF y texto.
- Un conjunto de fragmentos textuales (*chunks*) generados mediante segmentación del contenido para su indexación semántica.
- Tipos de datos predominantes:
  - Texto no estructurado (contenido académico)
  - Tablas embebidas en documentos PDF (cuando aplica)

Los documentos fueron transformados a formatos intermedios (`.txt` y `.md`) con el fin de facilitar su trazabilidad, análisis posterior y generación de representaciones vectoriales (*embeddings*).

---

## 2. Resumen de calidad de los datos

### 2.1 Valores faltantes

Dado que el corpus está compuesto principalmente por **texto no estructurado**, no se presentan valores faltantes en el sentido tradicional de bases de datos tabulares. No obstante, durante el proceso de extracción se identificaron los siguientes escenarios:

- Documentos PDF con texto parcialmente extraíble (por ejemplo, archivos escaneados o con capas de texto incompletas).
- Documentos que no contienen tablas, lo cual no se considera un error sino una característica propia del material académico.

Estos casos fueron documentados mediante archivos de metadatos y no implicaron la exclusión automática del contenido.

### 2.2 Errores y problemas detectados

Durante la preparación de los datos se identificaron y gestionaron los siguientes problemas:

- Ruido en la extracción de texto debido a codificaciones especiales o tipografías complejas.
- Advertencias generadas por librerías de procesamiento de PDFs (PyMuPDF, Camelot), las cuales fueron controladas mediante la supresión explícita de salidas estándar.
- Tablas con estructura irregular que no pudieron ser convertidas correctamente a formato CSV.

En todos los casos, se priorizó la preservación del texto principal como insumo para el asistente virtual.

### 2.3 Duplicados

No se detectaron documentos duplicados exactos a nivel de archivo. Sin embargo, se identificó la posible existencia de **contenido conceptualmente redundante** entre semanas académicas (por ejemplo, definiciones que se refuerzan a lo largo del curso), lo cual se considera adecuado y deseable desde el punto de vista pedagógico.

---

## 3. Variable objetivo

Este proyecto **no define una variable objetivo explícita** en el sentido tradicional de aprendizaje supervisado.

El objetivo del sistema es:

- Generar respuestas pedagógicamente adecuadas a preguntas formuladas por estudiantes, alineadas con el material oficial del curso.

La evaluación del desempeño del sistema combina:

- **RAGAS**: fundamentación en las fuentes (Faithfulness), relevancia de respuesta y precisión/cobertura del contexto.
- **DAMR (LLM-as-a-Judge)**: seis dimensiones pedagógicas — revelación de respuesta, provisión de guía, acción concreta, coherencia, tono del tutor y humanidad. La fundamentación factual se evalúa con RAGAS, no como dimensión DAMR; no se consideran identificación ni localización de errores (pensadas para remediación matemática o revisión de ejercicios).

Por tanto, la variable objetivo se expresa como un **conjunto de criterios cualitativos evaluados automáticamente**, más que como una etiqueta numérica.

---

## 4. Variables individuales

### 4.1 Variables de identificación

- Ruta de origen del documento.
- Semana académica asociada al contenido.
- Tipo de documento (PDF, texto plano o código).

### 4.2 Variables textuales

- Texto completo extraído del documento.
- Fragmentos textuales (*chunks*) generados para la indexación semántica.

Estas variables no son sometidas a transformaciones numéricas tradicionales, sino a procesos de limpieza textual, preservación semántica y generación de embeddings.

---

## 5. Ranking de variables

No se aplica un ranking tradicional de variables basado en correlación o importancia estadística.

En su lugar, la relevancia de los fragmentos se determina dinámicamente mediante:

- Similitud semántica entre la consulta del usuario y los embeddings del corpus.
- Recuperación de los fragmentos más relevantes (*top-k*) en función de cada consulta.

Este ranking es contextual y dependiente de la pregunta formulada por el estudiante.

---

## 6. Relación entre variables explicativas y objetivo

La relación entre los datos y el desempeño del asistente virtual se manifiesta principalmente en:

- La calidad y pertinencia del contenido curricular indexado.
- La adecuada granularidad de los fragmentos textuales.
- La coherencia entre las fuentes recuperadas y la respuesta generada.

Se observó que fragmentos bien contextualizados y alineados con las notas de clase producen respuestas más fundamentadas y reducen la probabilidad de alucinaciones.

---

## 7. Conclusiones del análisis de datos

El análisis exploratorio del corpus indica que los datos:

- Son adecuados y pertinentes para el desarrollo de un asistente virtual educativo.
- Presentan desafíos propios del procesamiento de texto no estructurado, abordables mediante una arquitectura RAG.
- Permiten evaluar no solo la exactitud de las respuestas, sino también su calidad pedagógica.

Este conjunto de datos constituye una base sólida para las fases posteriores de modelamiento, evaluación y despliegue del sistema.

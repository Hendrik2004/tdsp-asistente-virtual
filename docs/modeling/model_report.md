# Reporte del Modelo Final

Este documento describe el modelo final desarrollado en el proyecto **Prototipo de asistente virtual como apoyo al proceso de aprendizaje en una asignatura de análisis y visualización de datos, utilizando grandes modelos de lenguaje**, en coherencia con el *Reporte de Datos (data_summary.md)* y siguiendo la metodología **Team Data Science Process (TDSP)**.

---

## 1. Resumen Ejecutivo

El modelo final implementado corresponde a una **arquitectura Retrieval-Augmented Generation (RAG)** diseñada para ofrecer acompañamiento pedagógico contextualizado a estudiantes de la asignatura *Análisis y Visualización de Datos*.

El sistema integra:
- Un **corpus curricular** organizado por semanas académicas (descrito en `data_summary.md`),
- Un **mecanismo de recuperación semántica** basado en embeddings,
- Un **modelo de lenguaje generativo (LLM)**,
- Un esquema de evaluación automática basado en **RAGAS** y **LLM-as-a-Judge**.

Los resultados evidencian que la arquitectura RAG permite:
- Reducir alucinaciones mediante fundamentación explícita en las fuentes,
- Mantener coherencia conceptual con el material oficial del curso,
- Evaluar automáticamente tanto la calidad técnica como la calidad pedagógica de las respuestas.

---

## 2. Descripción del Problema

Tal como se describe en el *Resumen de Datos*, el proyecto no aborda un problema clásico de predicción supervisada, sino el diseño de un **sistema de apoyo al aprendizaje** basado en grandes modelos de lenguaje.

El problema central consiste en que los LLMs, utilizados de forma directa, pueden:
- Generar respuestas no alineadas con el contenido del curso,
- Introducir errores conceptuales,
- Revelar soluciones completas sin guía pedagógica,
- Carecer de control didáctico.

El objetivo del modelo es **generar respuestas guiadas, fundamentadas y formativas**, utilizando exclusivamente el corpus curricular, y evaluar su comportamiento mediante métricas automáticas alineadas con principios educativos.

---

## 3. Descripción del Modelo

El modelo final sigue una **arquitectura RAG**, coherente con la naturaleza de los datos descritos en `data_summary.md` (texto no estructurado, organizado por semanas).

### 3.1 Corpus curricular (Data)

El corpus corresponde al conjunto de documentos descritos en el *Reporte de Datos*, compuesto por:
- Notas de clase,
- Guías académicas,
- Transcripciones de sesiones,
- Material institucional recomendado.

Los documentos fueron preprocesados y segmentados en **fragmentos textuales (chunks)**, que constituyen la unidad básica de recuperación.

### 3.2 Modelo de embeddings

Se emplea un modelo de embeddings semánticos para representar:
- Los fragmentos del corpus,
- Las consultas de los estudiantes.

Estas representaciones vectoriales permiten calcular similitud semántica y constituyen la base del proceso de recuperación.

### 3.3 Motor de recuperación semántica (Retrieval)

El motor de recuperación selecciona los *top-k* fragmentos más relevantes para cada consulta.  
Esta etapa es crítica, ya que determina la **calidad del contexto** que condiciona la generación de la respuesta.

### 3.4 Modelo de lenguaje generativo (Generation)

El LLM genera la respuesta final utilizando:
- La consulta del usuario,
- El contexto recuperado,
- Un prompt diseñado para promover un **tono tutor-like** y evitar la entrega directa de soluciones cuando no corresponde.

El modelo no se entrena de forma supervisada; el conocimiento se incorpora dinámicamente mediante **recuperación aumentada (RAG)**.

### 3.5 Evaluación automática integrada

El modelo incorpora dos capas de evaluación:

- **RAGAS**: evaluación cuantitativa del pipeline RAG.
- **LLM-as-a-Judge**: evaluación cualitativa de dimensiones pedagógicas.

---

## 4. Evaluación del Modelo

La evaluación se alinea con la naturaleza de los datos y del problema descritos en `data_summary.md`.

### 4.1 Evaluación con RAGAS (calidad del pipeline RAG)

Las métricas RAGAS permiten evaluar cada etapa del sistema:

- **Context Precision**  
  Evalúa qué tan relevante es el contexto recuperado.  
  → Asociada directamente al **motor de recuperación**.

- **Context Recall**  
  Mide si el contexto contiene la información necesaria para responder la pregunta.  
  → Evalúa la cobertura semántica del **corpus y chunking**.

- **Faithfulness**  
  Determina si la respuesta está respaldada por el contexto recuperado.  
  → Evalúa la conexión entre **generación** y **datos**, penalizando alucinaciones.

- **Answer Relevancy**  
  Mide la alineación entre la pregunta y la respuesta final.  
  → Evalúa el desempeño global del **pipeline RAG**.

Estas métricas complementan el análisis exploratorio de datos, trasladando la calidad del corpus a métricas operativas del sistema.

### 4.2 Evaluación pedagógica con LLM-as-a-Judge (DAMR)

Dado que no existe una variable objetivo explícita (como se indica en `data_summary.md`), se emplea un evaluador automático (LLM-as-a-Judge) que califica las respuestas en **seis dimensiones pedagógicas DAMR**:

- Revelación de la respuesta (si el tutor revela o no la solución directa),
- Provisión de guía (andamiaje, pistas socráticas),
- Acción concreta sugerida al estudiante,
- Coherencia y claridad,
- Tono del tutor,
- Humanidad (naturalidad de la interacción).

La **fundamentación en las fuentes** (que la respuesta se apoye en el contexto recuperado) no forma parte de DAMR en este proyecto: se evalúa mediante **RAGAS** (métrica *Faithfulness*), evitando redundancia y manteniendo la separación entre calidad factual del pipeline (RAGAS) y calidad pedagógica del estilo de respuesta (DAMR). Tampoco se consideran las dimensiones de identificación ni localización de errores, por estar pensadas para escenarios de remediación matemática o revisión de ejercicios.

Este enfoque permite comparar modelos no solo por exactitud (RAGAS), sino por **alineación pedagógica** (DAMR), coherente con los objetivos del proyecto.

---

## 5. Conclusiones y Recomendaciones

En coherencia con el análisis de datos, se concluye que:

- La calidad del corpus curricular es determinante para el desempeño del modelo.
- La arquitectura RAG permite explotar eficazmente datos textuales no estructurados.
- RAGAS facilita el diagnóstico de fallos en recuperación o generación.
- LLM-as-a-Judge permite evaluar aspectos educativos no capturables por métricas tradicionales.

### Limitaciones
- Dependencia de la segmentación del texto.
- Costo computacional de la evaluación con LLMs.
- Sensibilidad a la cobertura del corpus.

### Recomendaciones
- Refinar estrategias de chunking por semana temática.
- Expandir el ground truth para evaluación RAGAS.
- Integrar evaluación con usuarios reales como fase futura.

---

## 6. Referencias

Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2023). *RAGAS: Automated evaluation of retrieval augmented generation*. arXiv. https://arxiv.org/abs/2309.15217

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). *Retrieval-augmented generation for knowledge-intensive NLP tasks*. In H. Larochelle, M. Ranzato, R. Hadsell, M. F. Balcan, & H. Lin (Eds.), *Advances in neural information processing systems* (Vol. 33, pp. 9459–9474). Curran Associates, Inc. https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html

Maurya, K. K. (2025). *Unifying AI tutor evaluation: An evaluation taxonomy for pedagogical ability assessment of LLM-powered AI tutors*. In *Proceedings of the 2025 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL 2025)* (pp. 789–808). Association for Computational Linguistics. https://aclanthology.org/2025.naacl-long.57/

Meta. (n.d.). *Faiss: A library for efficient similarity search and clustering of dense vectors*. GitHub. https://github.com/facebookresearch/faiss

Ollama. (2024). *Ollama: Get up and running with large language models locally*. GitHub. https://github.com/ollama/ollama

RAGAS. (n.d.). *RAGAS: Evaluation framework for retrieval augmented generation*. GitHub. https://github.com/explodinggradients/ragas

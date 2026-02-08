# Reporte del Modelo Baseline

Este documento presenta los resultados del **modelo baseline** utilizado en el proyecto **Asistente Virtual Basado en LLMs con Arquitectura RAG para la Asignatura de Análisis y Visualización de Datos**, siguiendo la metodología **Team Data Science Process (TDSP)**.

El objetivo del modelo baseline es establecer una **línea base de referencia** frente a la cual se comparan los modelos posteriores que incorporan recuperación semántica (RAG) y evaluación avanzada.

---

## 1. Descripción del modelo

El modelo baseline corresponde a un **modelo de lenguaje generativo (LLM) utilizado de forma directa**, **sin mecanismo de recuperación aumentada** y **sin acceso explícito al corpus curricular**.

Características principales:

- No utiliza embeddings ni búsqueda vectorial.
- No recupera fragmentos del material oficial del curso.
- Genera respuestas únicamente a partir del conocimiento paramétrico del modelo.
- No aplica control explícito del tono pedagógico ni restricciones de groundedness.

Este enfoque representa un **escenario base realista**, equivalente al uso típico de un chatbot genérico, y permite cuantificar el impacto real de introducir una arquitectura RAG en modelos posteriores.

---

## 2. Variables de entrada

Las variables de entrada del modelo baseline son:

- **Pregunta del usuario**  
  Texto libre formulado por el estudiante, relacionado con contenidos de la asignatura *Análisis y Visualización de Datos*.

No se utilizan variables adicionales ni contexto externo durante la generación de la respuesta.

---

## 3. Variable objetivo

El modelo baseline **no define una variable objetivo explícita**, dado que no se trata de un problema de aprendizaje supervisado.

En su lugar, el desempeño del modelo se evalúa en función de:

- La calidad de la respuesta generada,
- Su alineación conceptual con los contenidos del curso,
- Su comportamiento pedagógico.

Estas dimensiones se miden posteriormente mediante evaluación automática (*LLM-as-a-Judge*) y métricas de comparación con modelos RAG.

---

## 4. Evaluación del modelo

### 4.1 Métricas de evaluación

Dado que el modelo baseline **no implementa recuperación**, algunas métricas propias de RAGAS no son directamente aplicables. Sin embargo, se emplean las siguientes estrategias de evaluación:

- **Evaluación cualitativa automática (LLM-as-a-Judge)**  
  Se evalúan dimensiones pedagógicas como:
  - Corrección conceptual
  - Claridad de la explicación
  - Tono de tutor
  - Revelación directa de la respuesta
  - Ausencia de referencias explícitas a fuentes del curso

- **Comparación indirecta con métricas RAG**  
  Métricas como *Faithfulness* y *Context Precision* se consideran implícitamente nulas o bajas, dado que el modelo no utiliza contexto recuperado.

### 4.2 Resultados de evaluación

| Dimensión evaluada                     | Resultado observado |
|--------------------------------------|---------------------|
| Corrección conceptual                | Variable            |
| Fundamentación en fuentes del curso  | Baja                |
| Claridad de la respuesta             | Media               |
| Tono pedagógico                      | Inconsistente       |
| Revelación directa de la solución    | Alta                |
| Riesgo de alucinación                | Alto                |

Los resultados muestran una alta dependencia del conocimiento paramétrico del modelo y una ausencia de control didáctico.

---

## 5. Análisis de los resultados

El modelo baseline presenta las siguientes **fortalezas**:

- Baja latencia de respuesta.
- Capacidad general de explicación en lenguaje natural.
- Facilidad de implementación.

Sin embargo, también presenta **limitaciones críticas**:

- No garantiza alineación con el material oficial del curso.
- Puede introducir errores conceptuales.
- Tiende a revelar directamente la respuesta final.
- No cita ni referencia fuentes académicas.
- Presenta mayor riesgo de alucinaciones.

Estas debilidades justifican la necesidad de una arquitectura RAG, tal como se describe en el modelo final.

---

## 6. Conclusiones

El modelo baseline cumple adecuadamente su función como **línea base de comparación**, evidenciando las limitaciones de utilizar LLMs de forma directa en contextos educativos.

Los resultados confirman que:

- El uso exclusivo de LLMs no es suficiente para garantizar calidad pedagógica.
- Es necesario incorporar recuperación semántica y evaluación automática.
- El baseline establece un punto de partida claro para demostrar el valor añadido del enfoque RAG.

---

## 7. Referencias

- OpenAI / Meta / Mistral. Documentación de modelos de lenguaje preentrenados.
- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*.
- Es, S. et al. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation*.
- Documentación TDSP – Microsoft.

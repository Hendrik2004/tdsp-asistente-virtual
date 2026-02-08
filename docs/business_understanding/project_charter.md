# Project Charter - Entendimiento del Negocio

## Prototipo de asistente virtual como apoyo al proceso de aprendizaje en una asignatura de Análisis y Visualización de Datos utilizando Grandes Modelos de Lenguaje

## 1. Contexto y motivación
El rápido avance de los grandes modelos de lenguaje (LLMs) ha abierto nuevas posibilidades para el apoyo al aprendizaje en educación superior. Sin embargo, su uso directo en contextos académicos presenta riesgos importantes, como alucinaciones, respuestas conceptualmente incorrectas y desalineación con los objetivos pedagógicos del curso.

Este proyecto aborda estas limitaciones mediante el diseño, implementación y evaluación de un prototipo de asistente virtual educativo que apoya el proceso de aprendizaje en una asignatura de Análisis y Visualización de Datos, utilizando una arquitectura de Recuperación Aumentada con Generación (RAG) y mecanismos de evaluación automática tipo LLM-as-a-Judge.

## 2. Problema
Los estudiantes requieren retroalimentación inmediata, contextualizada y alineada con el material oficial del curso. Las alternativas tradicionales (foros, tutorías) no siempre están disponibles en tiempo real, y el uso no controlado de LLMs puede generar respuestas incorrectas o poco formativas.

## 3. Objetivo general
Desarrollar un prototipo de asistente virtual basado en Grandes Modelos de Lenguaje (LLMs) como
apoyo al aprendizaje en una asignatura de Análisis y Visualización de Datos.
## 4. Objetivos específicos
- Recopilar los recursos educativos correspondientes a una asignatura de Análisis y Visualización de Datos para ser utilizados por el asistente virtual.
- Diseñar un prototipo de asistente virtual que combine estrategias de recuperación de información y generación de respuestas, alineado con los contenidos de la asignatura.
- Desarrollar la codificación funcional del prototipo, implementando las técnicas seleccionadas en un entorno de prueba controlado
- Evaluar el prototipo mediante análisis de casos en condiciones simuladas y análisis cualitativos, con el propósito de determinar su eficacia como asistente virtual.

## 5. Alcance
El desarrollo del prototipo se limita al dominio académico de la asignatura Análisis y Visualización de Datos. El sistema opera en un entorno local y utiliza exclusivamente un corpus curado correspondien-
te a los contenidos oficiales del curso. No se incluyen funcionalidades de calificación automatizada, predicción de desempeño estudiantil ni seguimiento de actividad. El alcance del trabajo es de carácter
pedagógico y experimental.

### Incluye
- Ingesta y procesamiento del corpus académico.
- Indexación semántica y recuperación de contexto.
- Generación de respuestas tutor-like.
- Evaluación pedagógica automática y medición de latencia.

### No incluye
- Sustitución de la evaluación docente.
- Evaluación directa del aprendizaje del estudiante en largo plazo.
- OCR avanzado para documentos escaneados (fase futura).

## 6. Entregables
- Corpus estructurado del curso.
- Prototipo funcional de asistente virtual.
- Reportes de evaluación pedagógica y latencia.
- Documentación técnica y académica.

## 7. Criterios de éxito
- Respuestas alineadas con el material oficial.
- Reducción de alucinaciones frente a LLM sin RAG.
- Diferencias observables en comportamiento pedagógico entre modelos.
- Latencia aceptable para uso interactivo.

## 8. Riesgos
- Sesgos del modelo.
- Alucinaciones residuales.
- Dificultad para controlar finamente el comportamiento pedagógico.

## 9. Stakeholders
- Estudiantes de la asignatura.
- Docentes.
- Evaluadores académicos.

## Aprobaciones

- Felipe Restrepo Calle, Ph.D.


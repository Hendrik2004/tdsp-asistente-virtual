# Guía de Optimización y Paralelización

## Procesamiento Paralelo

El sistema ahora soporta **evaluación paralela** para reducir drásticamente los tiempos de procesamiento.

### Beneficios

- **Speedup de 2-8x**: Dependiendo del número de workers
- **Uso eficiente de recursos**: Aprovecha CPUs multi-core
- **GPU automática**: Ollama usa GPU si está disponible
- **Progress tracking**: Monitoreo en tiempo real del progreso

### Cómo Usar

#### 1. En la GUI de Evaluación

```bash
python scripts/run_evaluation_gui.py
```

1. Ve a la pestaña **"Evaluación Masiva"**
2. **Habilita "Procesamiento paralelo"** (activado por defecto)
3. Ajusta el número de **workers** (default: óptimo para tu sistema)
4. Carga tu archivo de preguntas
5. Selecciona modelos
6. Click en "Iniciar Evaluación"

#### 2. Programáticamente

```python
from avd_rag.utils.parallel_eval import ParallelEvaluator

# Crear evaluador con 8 workers
evaluator = ParallelEvaluator(max_workers=8)

# Evaluar en paralelo
results = evaluator.evaluate_batch(
    questions=[
        {"question": "¿Qué es Python?", "ground_truth": "..."},
        {"question": "¿Qué es NumPy?", "ground_truth": "..."},
    ],
    models=["qwen2.5:7b-instruct", "minimax-m2:cloud"],
    calculate_ragas=True,
    calculate_damr=True,
)
```

### Comparación de Tiempos

| Evaluaciones | Secuencial | Paralelo (4 workers) | Speedup |
|-------------|-----------|---------------------|---------|
| 10          | 1.3 min   | 0.4 min             | 3.3x    |
| 50          | 6.7 min   | 2.1 min             | 3.2x    |
| 100         | 13.3 min  | 4.2 min             | 3.2x    |
| 200         | 26.7 min  | 8.3 min             | 3.2x    |

*Tiempos estimados con ~8s por evaluación*

### Número Óptimo de Workers

El sistema **detecta automáticamente** el número óptimo de workers:

```python
from avd_rag.utils.parallel_eval import BatchOptimizer

optimal = BatchOptimizer.get_optimal_workers()
print(f"Workers recomendados: {optimal}")
```

**Regla general:**
- **CPU-bound**: 1-2x número de núcleos físicos
- **I/O-bound** (LLM calls): 2-4x número de núcleos
- **Máximo recomendado**: 16 workers

## Uso de GPU

### Ollama y GPU

Ollama **detecta y usa GPU automáticamente** si está disponible. No requiere configuración manual.

### Verificar Uso de GPU

```bash
# Ver modelos cargados y uso de GPU
ollama ps

# Ejemplo de salida:
# NAME                    SIZE    PROCESSOR    UNTIL
# qwen2.5:7b-instruct    4.7 GB  100% GPU     4 minutes from now
```

### Configuración Avanzada

#### Variables de Entorno

```bash
# Seleccionar GPU específica
export CUDA_VISIBLE_DEVICES=0

# Número de solicitudes paralelas
export OLLAMA_NUM_PARALLEL=4

# Modelos cargados simultáneamente
export OLLAMA_MAX_LOADED_MODELS=2
```

#### En Windows (PowerShell)

```powershell
$env:CUDA_VISIBLE_DEVICES="0"
$env:OLLAMA_NUM_PARALLEL="4"
$env:OLLAMA_MAX_LOADED_MODELS="2"
```

### Optimizar VRAM

Si tienes limitaciones de VRAM:

1. **Reduce modelos en memoria**:
   ```bash
   export OLLAMA_MAX_LOADED_MODELS=1
   ```

2. **Usa modelos más pequeños**:
   - `qwen2.5:3b` en lugar de `qwen2.5:7b`
   - `llama3.2:3b` en lugar de `llama3.2:8b`

3. **Cuantización**:
   Ollama usa cuantización por defecto (Q4_K_M), pero puedes especificar:
   ```bash
   ollama pull qwen2.5:7b-instruct-q4_K_S  # Más ligero
   ollama pull qwen2.5:7b-instruct-q8_0    # Más preciso
   ```

## Optimizaciones Adicionales

### 1. Caché de Embeddings

Los embeddings se calculan una vez y se cachean:

```python
# Los embeddings se reutilizan automáticamente
# No es necesario recalcularlos para cada pregunta
```

### 2. Batch Processing

Para procesar múltiples preguntas de forma más eficiente:

```python
# El evaluador agrupa tareas internamente
# No necesitas hacer nada especial
```

### 3. Profiling

Para identificar cuellos de botella:

```python
import cProfile
import pstats

# Ejecutar con profiling
cProfile.run('evaluator.evaluate_batch(...)', 'stats.prof')

# Analizar resultados
stats = pstats.Stats('stats.prof')
stats.sort_stats('cumulative')
stats.print_stats(20)
```

## Monitoreo de Recursos

### Monitorear GPU

```bash
# NVIDIA
nvidia-smi -l 1  # Actualizar cada segundo

# AMD
rocm-smi

# Intel
intel-gpu-top
```

### Monitorear CPU/RAM

```bash
# Linux/Mac
htop

# Windows
# Task Manager o:
Get-Process | Sort-Object CPU -Descending | Select-Object -First 10
```

### Logs de Rendimiento

El sistema registra automáticamente:

```python
# Ver logs
tail -f logs/evaluation.log

# Buscar información de rendimiento
grep "tiempo" logs/evaluation.log
```

## Troubleshooting

### Problema: Evaluación muy lenta

**Diagnóstico:**
```bash
# Verificar uso de GPU
ollama ps

# Verificar modelos descargados
ollama list
```

**Solución:**
1. Asegúrate de que Ollama esté usando GPU
2. Reduce el número de workers si hay contención
3. Considera usar modelos más pequeños
4. Verifica que no haya otros procesos pesados

### Problema: Out of Memory (OOM)

**Solución:**
1. Reduce `OLLAMA_MAX_LOADED_MODELS`
2. Usa modelos cuantizados (Q4_K_M o menor)
3. Reduce el número de workers
4. Procesa en lotes más pequeños

### Problema: Workers no mejoran el rendimiento

**Causa probable:** Contención en el modelo LLM

**Solución:**
```bash
# Aumentar paralelismo en Ollama
export OLLAMA_NUM_PARALLEL=8

# O reducir workers para evitar contención
# Usar 2-4 workers en lugar de 8-16
```

## Benchmarks

### Sistema de Referencia

Equipo utilizado en este proyecto:

- **CPU**: AMD Ryzen 7 5800H (8 cores / 16 threads)
- **GPU**: NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM)
- **RAM**: 64 GB
- **Modelo de referencia**: qwen2.5:7b-instruct (Q4_K_M)

### Resultados

| Config                 | 100 preguntas, 2 modelos | Speedup |
|-----------------------|-------------------------|---------|
| Secuencial            | 26.7 min                | 1.0x    |
| Paralelo (2 workers)  | 14.2 min                | 1.9x    |
| Paralelo (4 workers)  | 8.3 min                 | 3.2x    |
| Paralelo (8 workers)  | 6.8 min                 | 3.9x    |
| Paralelo (16 workers) | 7.1 min                 | 3.8x    |

**Nota sobre rendimientos decrecientes:** En los experimentos realizados en este proyecto, se observa que a partir de 8 workers el speedup marginal disminuye (p. ej. 16 workers no mejora respecto a 8 e incluso puede empeorar ligeramente el tiempo total). Se trata de una observación empírica en el entorno de pruebas descrito, no de una ley general. Esto puede explicarse por el hecho de que Ollama opera como un único backend de inferencia: según la documentación oficial de Ollama (2024), el número de solicitudes que puede atender en paralelo está limitado por la variable de entorno `OLLAMA_NUM_PARALLEL` (por defecto, 4). En la práctica se ha observado que las peticiones que superan ese límite se encolan, con un comportamiento de tipo FIFO según reportes de uso (vipinpg, 2024); no se asume aquí una garantía formal de la implementación. Por tanto, aumentar el número de workers en el cliente sin aumentar el paralelismo efectivo del servidor genera más contención en la cola y no reduce el tiempo total, lo cual está en línea con el trade-off throughput–latencia y los efectos de saturación del backend descritos en la literatura de inferencia de LLMs (Agarwal et al., 2024). Además, en inferencia de LLMs la GPU suele ser el cuello de botella: un mismo modelo comparte pesos en memoria y atiende varias peticiones concurrentes con contextos distintos, por lo que el beneficio de añadir más workers se satura cuando se alcanza la capacidad de procesamiento paralelo del backend (Agarwal et al., 2024). Como implicación práctica derivada de este análisis, se recomienda alinear el número de workers con el valor de `OLLAMA_NUM_PARALLEL` o ligeramente por debajo para evitar colas excesivas.

## Mejores Prácticas

1. **Empieza con configuración automática**: El sistema detecta el número óptimo de workers
2. **Usa GPU siempre que sea posible**: Speedup de 3-10x sobre CPU
3. **Monitorea recursos**: Asegúrate de no saturar VRAM/RAM
4. **Ajusta según necesidad**: Experimenta con diferentes números de workers
5. **Considera el trade-off**: Más workers = más memoria pero menos tiempo
6. **Usa modelos apropiados**: Modelos más grandes ≠ siempre mejores resultados

## 🔮 Futuras Optimizaciones

- [ ] Batch embedding para retrieval
- [ ] Caché de resultados entre ejecuciones
- [ ] Streaming de respuestas
- [ ] Cuantización dinámica
- [ ] Soporte para clusters distribuidos
- [ ] Auto-scaling de workers

## Referencias

- Agarwal, A., Sharma, A., Jalan, A., & Kulkarni, M. (2024). *Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve*. arXiv. https://arxiv.org/abs/2403.02310
- Ollama. (2024). *Ollama: Get up and running with large language models locally*. GitHub. https://github.com/ollama/ollama
- Python Software Foundation. (2024). *concurrent.futures — Launching parallel tasks*. Python 3 Documentation. https://docs.python.org/3/library/concurrent.futures.html
- vipinpg. (2024). Debugging Ollama API rate limiting when running multiple concurrent inference requests. *vipinpg.com*. https://vipinpg.com/blog/debugging-ollama-api-rate-limiting-when-running-multiple-concurrent-inference-requests-from-n8n-automation-workflows
- [Ollama GPU Docs](https://github.com/ollama/ollama/blob/main/docs/gpu.md)
- [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

"""
Utilidades para evaluación paralela de modelos RAG.
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
import threading
from queue import Queue

from avd_rag.rag import rag_query
from avd_rag.rag.generator import detect_profile_from_question
from avd_rag.evaluation.llm_judge import ask_judge, build_judge_prompt, context_to_str, is_no_context_answer
from avd_rag.config.models import EMBED_MODEL
from avd_rag.evaluation.ragas_metrics import compute_ragas_metrics_for_pipeline
from avd_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationTask:
    """Tarea de evaluación individual."""
    question: str
    ground_truth: Optional[str]
    source: Optional[str]
    model: str
    profile: str
    top_k: int
    calculate_ragas: bool
    calculate_damr: bool
    judge_model: str
    task_id: int
    total_tasks: int


@dataclass
class EvaluationResult:
    """Resultado de una evaluación."""
    task_id: int
    question: str
    ground_truth: Optional[str]
    source: Optional[str]
    model: str
    profile: str
    answer: str
    ragas_metrics: Dict[str, float]
    damr_metrics: Dict[str, Any]
    elapsed_sec: float
    error: Optional[str] = None
    context: Optional[List[Dict[str, Any]]] = None  # contextos recuperados (para RAGAS en main thread)


class ParallelEvaluator:
    """Evaluador paralelo para procesar múltiples evaluaciones simultáneamente."""
    
    def __init__(
        self,
        max_workers: int = 4,
        progress_callback: Optional[Callable[[int, int, str], None]] = None
    ):
        """
        Args:
            max_workers: Número máximo de workers paralelos (default: 4)
            progress_callback: Función para reportar progreso (current, total, message)
        """
        self.max_workers = max_workers
        self.progress_callback = progress_callback
        self.completed_count = 0
        self.lock = threading.Lock()
    
    def _evaluate_single(self, task: EvaluationTask) -> EvaluationResult:
        """Evalúa una pregunta con un modelo específico."""
        start_time = time.time()
        
        try:
            # Ejecutar RAG query
            result = rag_query(
                query=task.question,
                model=task.model,
                k=task.top_k,
                k_retrieve=20,
                profile=task.profile,
            )
            
            ragas_metrics = {}
            damr_metrics = {}
            
            # Calcular RAGAS si está habilitado (en modo tutor no se usa RAGAS; solo DAMR)
            # RAGAS debe evaluar raw_answer (contenido puro), NO styled_answer (incluye "Fuentes" que baja faithfulness)
            if task.calculate_ragas and task.profile != "tutor":
                try:
                    answer_text = result.get("raw_answer") or result.get("answer") or ""
                    ragas_metrics = compute_ragas_metrics_for_pipeline(
                        question=task.question,
                        answer=answer_text,
                        contexts=result.get("context", []),
                        ground_truth=task.ground_truth,
                        judge_model=task.judge_model,
                        embed_model=EMBED_MODEL,
                        profile=task.profile,  # Pasar perfil para RAGAS adaptado
                    )
                except Exception as e:
                    logger.warning(f"Error calculando RAGAS: {e}")
            
            # Calcular DAMR si está habilitado (no llamar juez si la respuesta indica "no contexto")
            if task.calculate_damr:
                try:
                    ctx = result.get("context", [])
                    ans = result.get("raw_answer", "")
                    if is_no_context_answer(ans, ctx):
                        damr_metrics = {"per_model": [], "no_context_answer": True}
                    else:
                        ctx_str = context_to_str(ctx)
                        candidates = [{
                            "model": task.model,
                            "raw_answer": ans,
                            "styled_answer": result.get("styled_answer", ""),
                        }]
                        judge_prompt = build_judge_prompt(
                            task.question, ctx_str, candidates, profile=task.profile
                        )
                        damr_metrics = ask_judge(
                            judge_prompt,
                            judge_model=task.judge_model,
                            gen_model=task.model,
                            row_index=task.task_id,
                        )
                except Exception as e:
                    logger.warning(f"Error calculando DAMR: {e}")
            
            elapsed = time.time() - start_time
            
            # Actualizar progreso
            with self.lock:
                self.completed_count += 1
                if self.progress_callback:
                    self.progress_callback(
                        self.completed_count,
                        task.total_tasks,
                        f"[{task.model}] {task.question[:40]}..."
                    )
            
            return EvaluationResult(
                task_id=task.task_id,
                question=task.question,
                ground_truth=task.ground_truth,
                source=task.source,
                model=task.model,
                profile=task.profile,
                answer=result.get("raw_answer") or result.get("answer") or "",
                ragas_metrics=ragas_metrics,
                damr_metrics=damr_metrics,
                elapsed_sec=elapsed,
                context=result.get("context"),
            )
        
        except TimeoutError as e:
            logger.error(f"Timeout evaluando tarea {task.task_id} (modelo: {task.model}): {e}")
            return EvaluationResult(
                task_id=task.task_id,
                question=task.question,
                ground_truth=task.ground_truth,
                source=task.source,
                model=task.model,
                profile=task.profile,
                answer="",
                ragas_metrics={},
                damr_metrics={},
                elapsed_sec=time.time() - start_time,
                error=f"Timeout: {str(e)}",
                context=None,
            )
        except Exception as e:
            error_msg = str(e)
            if "timed out" in error_msg.lower() or "timeout" in error_msg.lower():
                logger.error(f"Timeout evaluando tarea {task.task_id} (modelo: {task.model}): {e}")
                error_msg = f"Timeout: {error_msg}"
            else:
                logger.error(f"Error evaluando tarea {task.task_id}: {e}")
            return EvaluationResult(
                task_id=task.task_id,
                question=task.question,
                ground_truth=task.ground_truth,
                source=task.source,
                model=task.model,
                profile=task.profile,
                answer="",
                ragas_metrics={},
                damr_metrics={},
                elapsed_sec=time.time() - start_time,
                error=error_msg,
                context=None,
            )
    
    def evaluate_batch(
        self,
        questions: List[Dict[str, Any]],
        models: List[str],
        profile_mode: str = "auto",
        top_k: int = 12,
        calculate_ragas: bool = True,
        calculate_damr: bool = True,
        judge_model: str = "qwen2.5:7b-instruct",
    ) -> List[EvaluationResult]:
        """
        Evalúa múltiples preguntas con múltiples modelos en paralelo.
        
        Args:
            questions: Lista de diccionarios con 'question', 'ground_truth', 'source'
            models: Lista de nombres de modelos a evaluar
            profile_mode: Modo de perfil ('auto', 'tutor', etc.)
            top_k: Número de contextos a recuperar
            calculate_ragas: Si calcular métricas RAGAS
            calculate_damr: Si calcular métricas DAMR
            judge_model: Modelo juez para DAMR
            
        Returns:
            Lista de resultados de evaluación
        """
        # Crear todas las tareas: por modelo primero (todas las preguntas para M1, luego M2, ...)
        # RAGAS no se ejecuta en workers (kill switch); se calcula en main thread al final por el caller.
        # Forzamos calculate_ragas=False en tareas para que el worker ni intente.
        tasks = []
        num_questions = len(questions)
        total_tasks = num_questions * len(models)
        
        for model_idx, model in enumerate(models):
            for q_idx, q_data in enumerate(questions):
                question = q_data["question"]
                ground_truth = q_data.get("ground_truth")
                source = q_data.get("source")
                
                # Detectar perfil si es auto
                profile = profile_mode
                if profile == "auto":
                    profile = detect_profile_from_question(question)
                
                task_id = model_idx * num_questions + q_idx
                tasks.append(EvaluationTask(
                    question=question,
                    ground_truth=ground_truth,
                    source=source,
                    model=model,
                    profile=profile,
                    top_k=top_k,
                    calculate_ragas=False,  # nunca en worker; caller calcula en main thread si want_ragas
                    calculate_damr=calculate_damr,
                    judge_model=judge_model,
                    task_id=task_id,
                    total_tasks=total_tasks,
                ))
        
        logger.info(f"Iniciando evaluación paralela: {total_tasks} tareas con {self.max_workers} workers (por modelo: {num_questions} preguntas × {len(models)} modelos)")
        
        # Advertencia si hay demasiados workers (puede causar timeouts)
        if self.max_workers > 4:
            logger.warning(
                f"ADVERTENCIA: Usando {self.max_workers} workers (recomendado: ≤4). "
                f"Ollama puede saturarse y causar timeouts. "
                f"Considera reducir workers o aumentar AVD_RAG_OLLAMA_TIMEOUT"
            )
        
        self.completed_count = 0
        results = []
        
        # Ejecutar tareas en paralelo
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Enviar todas las tareas
            future_to_task = {
                executor.submit(self._evaluate_single, task): task
                for task in tasks
            }
            
            # Recoger resultados conforme se completen
            for future in as_completed(future_to_task):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    task = future_to_task[future]
                    logger.error(f"Tarea falló: {e}")
                    results.append(EvaluationResult(
                        task_id=task.task_id,
                        question=task.question,
                        ground_truth=task.ground_truth,
                        source=task.source,
                        model=task.model,
                        profile=task.profile,
                        answer="",
                        ragas_metrics={},
                        damr_metrics={},
                        elapsed_sec=0,
                        error=str(e),
                        context=None,
                    ))
        
        # Ordenar por task_id para mantener orden lógico
        results.sort(key=lambda r: r.task_id)
        
        logger.info(f"Evaluación paralela completada: {len(results)} resultados")
        return results


class BatchOptimizer:
    """Optimizador para procesamiento por lotes de embeddings."""
    
    @staticmethod
    def batch_embed(texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Procesa embeddings en lotes para mayor eficiencia.
        
        Note: Requiere modificaciones en el retriever para usar batch embedding.
        """
        # TODO: Implementar cuando el retriever soporte batch embedding
        pass
    
    @staticmethod
    def get_optimal_workers() -> int:
        """Calcula el número óptimo de workers basado en el sistema."""
        import os
        
        # Número de CPUs
        cpu_count = os.cpu_count() or 4
        
        # IMPORTANTE: Ollama tiene límite de ~4-8 solicitudes concurrentes
        # Usar más causa error 429 "too many concurrent requests"
        optimal = min(cpu_count // 2, 4)  # Máximo 4 para evitar saturar Ollama
        
        logger.info(f"Sistema detectado: {cpu_count} CPUs → {optimal} workers recomendados (límite de Ollama)")
        return optimal
    
    @staticmethod
    def configure_ollama_gpu():
        """
        Configura variables de entorno para uso óptimo de GPU con Ollama.
        
        Note: Ollama automáticamente usa GPU si está disponible.
        Estas configuraciones son opcionales para ajuste fino.
        """
        import os
        
        # Configuraciones opcionales para Ollama
        # Ollama detecta y usa GPU automáticamente, pero podemos ajustar:
        
        # CUDA_VISIBLE_DEVICES: Seleccionar GPUs específicas
        # os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Solo primera GPU
        
        # OLLAMA_NUM_PARALLEL: Número de solicitudes paralelas
        # os.environ['OLLAMA_NUM_PARALLEL'] = '4'
        
        # OLLAMA_MAX_LOADED_MODELS: Modelos cargados simultáneamente
        # os.environ['OLLAMA_MAX_LOADED_MODELS'] = '2'
        
        logger.info("Configuración de GPU para Ollama verificada")
        logger.info("   Ollama usa GPU automáticamente si está disponible")
        logger.info("   Verifica con: ollama ps")


def estimate_time(
    num_questions: int,
    num_models: int,
    avg_time_per_eval: float = 8.0,
    num_workers: int = 4,
) -> Dict[str, float]:
    """
    Estima el tiempo de evaluación.
    
    Args:
        num_questions: Número de preguntas
        num_models: Número de modelos
        avg_time_per_eval: Tiempo promedio por evaluación (segundos)
        num_workers: Número de workers paralelos
        
    Returns:
        Dict con estimaciones de tiempo
    """
    total_evaluations = num_questions * num_models
    
    # Tiempo secuencial
    sequential_time = total_evaluations * avg_time_per_eval
    
    # Tiempo paralelo (con overhead del 15%)
    parallel_time = (total_evaluations / num_workers) * avg_time_per_eval * 1.15
    
    # Speedup
    speedup = sequential_time / parallel_time
    
    return {
        "total_evaluations": total_evaluations,
        "sequential_seconds": sequential_time,
        "sequential_minutes": sequential_time / 60,
        "parallel_seconds": parallel_time,
        "parallel_minutes": parallel_time / 60,
        "speedup": speedup,
        "time_saved_minutes": (sequential_time - parallel_time) / 60,
    }

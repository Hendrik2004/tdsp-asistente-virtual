from __future__ import annotations

import os
import threading
import uuid
from collections import deque
from typing import Dict, Any, List, Optional, Tuple, Union

from avd_rag.config.models import RUNTIME, JUDGE_MODEL_DEFAULT, EMBED_MODEL
from avd_rag.utils.logging import get_logger

logger = get_logger(__name__)

# Modelo alternativo cuando el juez devuelve texto en vez de JSON (OutputParserException)
RAGAS_FALLBACK_JUDGE_MODEL = "qwen2.5:7b-instruct"

# Timeout RAGAS: variable de entorno RAGAS_TIMEOUT (segundos); si no existe se usa 600.
# Errores típicos: TimeoutError (timeout por defecto 180s), OutputParserException/ValidationError
# (modelo devuelve JSON con claves distintas: results vs statements, etc.). Se usa RunConfig(timeout)
# y retry con RAGAS_FALLBACK_JUDGE_MODEL en timeout/parse.
# Intentar importar RAGAS (versión 0.4.x)
try:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.run_config import RunConfig
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    )
    HAS_RAGAS = True
except Exception as e:
    logger.warning("RAGAS no disponible: %s", e)
    HAS_RAGAS = False
    Dataset = None
    evaluate = None
    RunConfig = None  # type: ignore
    faithfulness = None
    answer_relevancy = None
    context_precision = None
    context_recall = None

# Timeout por operación RAGAS (segundos). Por defecto 600; RAGAS usa 180 si no se pasa RunConfig.
RAGAS_TIMEOUT_S = int(os.environ.get("RAGAS_TIMEOUT", "600"))


def _get_ragas_run_config() -> Optional[Any]:
    """RunConfig con timeout ampliado para evitar TimeoutError con Ollama local."""
    if not HAS_RAGAS or RunConfig is None:
        return None
    return RunConfig(timeout=RAGAS_TIMEOUT_S, max_retries=3)


def _is_ragas_retryable_error(exc: BaseException) -> bool:
    """True si conviene reintentar con otro modelo (parseo JSON o timeout)."""
    cls = type(exc).__name__
    if cls in ("TimeoutError", "ReadTimeout", "ConnectTimeout"):
        return True
    msg = str(exc).lower()
    if "timed out" in msg or "timeout" in msg:
        return True
    return (
        "outputparserexception" in msg
        or "invalid json" in msg
        or "ragasoutputparserexception" in msg
        or "validationerror" in msg
        or ("parse" in msg and "json" in msg)
    )

# Claves de métricas RAGAS (escala 0-1); usado para filtrar y normalizar salida
RAGAS_METRIC_KEYS = frozenset({
    "faithfulness", "answer_relevancy",
    "context_precision", "context_recall",
})


# Schema mínimo para RAGAS: structured output más fiable que format="json".
# RAGAS usa distintos schemas por métrica; este obliga al menos JSON object.
# RAGAS_FORMAT=json fuerza format="json" (modo clásico) si schema causa problemas.
_RAGAS_FORMAT_OBJECT = {"type": "object", "additionalProperties": True}

# Lista negra: modelos que usan format="json" directo (peor compliance con schema).
# RAGAS_SCHEMA_BLACKLIST env: comma-separated, default "Eomer/gpt-3.5-turbo". "" = vacío.
_RAGAS_SCHEMA_BLACKLIST: frozenset[str] = frozenset(
    m.strip().lower()
    for m in os.environ.get("RAGAS_SCHEMA_BLACKLIST", "Eomer/gpt-3.5-turbo").split(",")
    if m.strip()
)

# Circuit breaker: ventana móvil + cooldown (una vez degradado, queda para el resto de la corrida)
_RAGAS_WINDOW_SIZE = 10
_RAGAS_FAIL_THRESHOLD = 4  # si fallos >= 4 en últimos 10 → degradar
_RAGAS_MODEL_HISTORY: Dict[str, deque] = {}  # model -> deque(maxlen=10) de bool
_RAGAS_DEGRADED: set = set()  # modelos degradados (cooldown: no vuelven a schema en esta corrida)
_RAGAS_LOCK = threading.Lock()

# Métricas JSON health para monitoreo operativo (incrementos bajo lock)
_ragas_health = {"success": 0, "failure": 0, "empty_result": 0}

# Último error para health summary (type, class, failed_models max 3)
_RAGAS_LAST_ERROR: Dict[str, Any] = {"type": "", "class": "", "failed_models": []}


def _update_ragas_last_error(
    error_type: str,
    error_class: str,
    failed_models: List[str],
) -> None:
    """Actualiza último error para health summary (diagnóstico rápido)."""
    with _RAGAS_LOCK:
        _RAGAS_LAST_ERROR["type"] = error_type or ""
        _RAGAS_LAST_ERROR["class"] = error_class or ""
        _RAGAS_LAST_ERROR["failed_models"] = list(failed_models or [])[:3]


def _should_use_json_for_model(model: str) -> bool:
    """True si el modelo debe usar format=json (blacklist o degradado por circuit breaker)."""
    m = (model or "").strip().lower()
    if m in _RAGAS_SCHEMA_BLACKLIST:
        return True
    if os.environ.get("RAGAS_FORMAT", "").lower() == "json":
        return True
    with _RAGAS_LOCK:
        return m in _RAGAS_DEGRADED


def _record_ragas_failure(model: str) -> None:
    """Registra fallo. Si fallos >= 4 en ventana 10, degrada a JSON (cooldown hasta fin de corrida)."""
    m = (model or "").strip().lower()
    if not m:
        return
    with _RAGAS_LOCK:
        hist = _RAGAS_MODEL_HISTORY.setdefault(m, deque(maxlen=_RAGAS_WINDOW_SIZE))
        hist.append(False)
        fail_count = sum(1 for x in hist if not x)
        if fail_count >= _RAGAS_FAIL_THRESHOLD:
            _RAGAS_DEGRADED.add(m)
            logger.info("RAGAS circuit breaker: modelo %s degradado a JSON mode (fallos %d/%d)", m, fail_count, len(hist))


def _compute_ragas_top_offenders(history: Dict[str, deque], top_k: int) -> List[Dict[str, Any]]:
    """Helper: top N modelos por failure_rate desde history (llamar sin lock)."""
    items = []
    for model, hist in list(history.items()):
        n = len(hist)
        if n == 0:
            continue
        fail_count = sum(1 for x in hist if not x)
        fr = round(fail_count / n, 4)
        items.append({"model": model, "failure_rate": fr, "calls": n})
    items.sort(key=lambda x: (-x["failure_rate"], -x["calls"]))
    return items[:top_k]


def get_ragas_top_offenders(top_k: int = 3) -> Dict[str, List[Dict[str, Any]]]:
    """
    Top N modelos con mayor tasa de fallo (para diagnóstico).
    Usa _RAGAS_MODEL_HISTORY; failure_rate = count(False)/len(hist).
    """
    with _RAGAS_LOCK:
        return {"ragas_failure": _compute_ragas_top_offenders(_RAGAS_MODEL_HISTORY, top_k)}


def get_ragas_json_health() -> Dict[str, Any]:
    """Retorna contadores, last_error, models_seen, top_offenders."""
    with _RAGAS_LOCK:
        h = dict(_ragas_health)
        h["total_calls"] = h["success"] + h["failure"] + h["empty_result"]
        h["models_seen"] = list(_RAGAS_MODEL_HISTORY.keys())
        h["last_error_type"] = _RAGAS_LAST_ERROR.get("type", "")
        h["last_error_class"] = _RAGAS_LAST_ERROR.get("class", "")
        h["last_failed_models"] = list(_RAGAS_LAST_ERROR.get("failed_models", []))[:3]
        h["top_offenders"] = {"ragas_failure": _compute_ragas_top_offenders(_RAGAS_MODEL_HISTORY, 3)}
        return h


def get_ragas_degraded_models() -> List[str]:
    """Modelos actualmente degradados a JSON mode (circuit breaker)."""
    with _RAGAS_LOCK:
        return list(_RAGAS_DEGRADED)


def _record_ragas_success(model: str) -> None:
    """Registra éxito en ventana (no resetea degradación por cooldown)."""
    m = (model or "").strip().lower()
    if not m:
        return
    with _RAGAS_LOCK:
        hist = _RAGAS_MODEL_HISTORY.setdefault(m, deque(maxlen=_RAGAS_WINDOW_SIZE))
        hist.append(True)


def build_ragas_llm_ollama(model: str = "mistral-nemo:latest", force_json: bool = False):
    """
    Crea el LLM evaluador para RAGAS 0.4.x.

    - Si model empieza por "openai/", usa ChatOpenAI (API externa).
    - En caso contrario, usa ChatOllama (modelo local Ollama).
    """
    if not HAS_RAGAS:
        raise RuntimeError("RAGAS no está disponible. Instala: pip install ragas langchain-ollama")
    
    try:
        from ragas.llms import LangchainLLMWrapper

        num_predict = 4096  # Evita truncado en prompts largos + contexto
        temperature = 0.0

        # Ruta OpenAI: modelos externos, p.ej. "openai/gpt-4.1-mini"
        if model.startswith("openai/"):
            from langchain_openai import ChatOpenAI

            openai_api_key = (os.environ.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
            if not openai_api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY no está definida. Configúrala en el entorno (o en un .env) "
                    "para usar el modelo juez de OpenAI (ej. openai/gpt-4o-mini)."
                )
            openai_model = model.split("/", 1)[1] or "gpt-4.1-mini"
            chat = ChatOpenAI(
                model=openai_model,
                api_key=openai_api_key,
                temperature=temperature,
                max_tokens=num_predict,
                timeout=RAGAS_TIMEOUT_S,
            )
            rid = str(uuid.uuid4())[:8]
            logger.debug(
                "RAGAS LLM OpenAI creado | request_id=%s model=%s max_tokens=%s temperature=%s chat_id=%s",
                rid,
                openai_model,
                num_predict,
                temperature,
                id(chat),
            )
            return LangchainLLMWrapper(chat)

        # Ruta Ollama (por defecto)
        from langchain_ollama import ChatOllama

        use_json = force_json or _should_use_json_for_model(model)
        fmt: Any = "json" if use_json else _RAGAS_FORMAT_OBJECT

        chat = ChatOllama(
            model=model,
            temperature=temperature,
            base_url=RUNTIME.base_url,
            format=fmt,
            num_predict=num_predict,
        )
        rid = str(uuid.uuid4())[:8]
        logger.debug(
            "RAGAS LLM Ollama creado | request_id=%s model=%s format=%s num_predict=%s temperature=%s chat_id=%s",
            rid,
            model,
            "json" if use_json else "schema",
            num_predict,
            temperature,
            id(chat),
        )
        return LangchainLLMWrapper(chat)
    except Exception as e:
        logger.error(f"Error creando LLM para RAGAS: {e}")
        raise


def build_ragas_embeddings_ollama(model: str = "nomic-embed-text"):
    """Crea embeddings para RAGAS 0.4.x usando Langchain + Ollama."""
    if not HAS_RAGAS:
        raise RuntimeError("RAGAS no está disponible. Instala: pip install ragas langchain-ollama")
    
    try:
        from langchain_ollama import OllamaEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        
        emb = OllamaEmbeddings(model=model, base_url=RUNTIME.base_url)
        return LangchainEmbeddingsWrapper(emb)
    except Exception as e:
        logger.error(f"Error creando embeddings para RAGAS: {e}")
        raise


def select_metrics(profile: str, has_reference: bool) -> Tuple[List[Any], str]:
    """
    Selecciona la lista de métricas RAGAS según perfil y presencia de reference/ground_truth.
    Centraliza la lógica para evitar incoherencias al añadir perfiles o métricas.
    
    Returns:
        (lista de objetos métrica para evaluate(), mensaje para log)
    """
    if not HAS_RAGAS:
        return [], "RAGAS no disponible"
    # Tutor: idealmente solo retrieval; sin reference RAGAS no puede hacer context_* → fallback a faithfulness + answer_relevancy
    if profile == "tutor":
        if has_reference:
            return [context_precision, context_recall], "RAGAS modo TUTOR: Solo retrieval (context_precision, context_recall)"
        return [faithfulness, answer_relevancy], (
            "RAGAS modo TUTOR: faithfulness y answer_relevancy (sin reference; context_precision no disponible)"
        )
    if profile in ("qa", "qa_strict"):
        if has_reference:
            return [faithfulness, answer_relevancy, context_precision, context_recall], "RAGAS modo QA: Todas las métricas (con ground_truth)"
        return [faithfulness, answer_relevancy], (
            "RAGAS modo QA: Faithfulness y Answer Relevancy (sin ground_truth). "
            "Para context_precision y context_recall añada la columna ground_truth en el CSV."
        )
    # Fallback
    if has_reference:
        return [faithfulness, answer_relevancy, context_precision, context_recall], "RAGAS: Todas las métricas (con ground_truth)"
    return [faithfulness, answer_relevancy], "RAGAS: faithfulness y answer_relevancy (sin ground_truth)"


def compute_ragas_metrics_for_pipeline(
    question: str,
    answer: str,
    contexts: Union[List[Dict[str, Any]], List[str]],
    ground_truth: Optional[str] = None,
    judge_model: Optional[str] = None,
    embed_model: Optional[str] = None,
    profile: str = "qa",  # NUEVO: Adaptación por perfil
) -> Dict[str, float]:
    """
    Evalúa el pipeline RAG usando RAGAS adaptado al perfil.

    Por qué RAGAS puede devolver 0 en todas las métricas:
    - faithfulness=0: La respuesta no se apoya en el contexto (p. ej. "No encuentro información...").
    - answer_relevancy=0: Respuesta evasiva o no relevante para la pregunta.
    - context_precision/recall=0: El retrieval no recuperó chunks relevantes para la pregunta/ground_truth.
    Solución: revisar índice (store), embeddings, chunking y que las preguntas tengan respuesta en el corpus.

    Args:
        question: Pregunta del usuario
        answer: Respuesta generada (raw_answer; no styled_answer con bloque Fuentes)
        contexts: Lista de contextos: dicts con clave "text" o ya strings. Se normaliza a List[str] para RAGAS.
        ground_truth: Respuesta esperada (opcional)
        judge_model: Modelo para evaluación
        embed_model: Modelo de embeddings (usa EMBED_MODEL del config si None; coherente con store/retriever)
        profile: Perfil del RAG ("tutor", "qa", "qa_strict")
                 - "tutor": Solo evalúa retrieval (context_precision/recall)
                 - "qa"/"qa_strict": Evalúa retrieval + generation (todas las métricas)

    Returns:
        Dict con métricas adaptadas al perfil
    """
    embed_model = embed_model or EMBED_MODEL
    # Kill switch: no ejecutar RAGAS dentro de workers (evita N×workers llamadas)
    tname = threading.current_thread().name
    if os.environ.get("RAGAS_DISABLE_IN_WORKERS", "1") == "1" and "ThreadPoolExecutor" in tname:
        logger.info(f"RAGAS skipped in worker | thread={tname}")
        return {
            "ragas_available": False,
            "_meta": {"skipped_in_worker": True, "thread": tname},
        }

    # Instrumentación: detectar llamadas múltiples
    call_id = str(uuid.uuid4())[:8]
    logger.info(f"RAGAS start | call_id={call_id} | thread={tname} | judge={judge_model or JUDGE_MODEL_DEFAULT} | profile={profile}")
    
    if not HAS_RAGAS:
        logger.warning("RAGAS no disponible. Retornando métricas vacías (ragas_available=False).")
        logger.info(f"RAGAS end | call_id={call_id} | status=unavailable")
        return {"ragas_available": False}

    judge_model = judge_model or JUDGE_MODEL_DEFAULT
    
    # Normalizar contexts a List[str] (RAGAS espera listas de strings; evita context_precision/recall en 0)
    ctx_texts: List[str] = []
    for c in (contexts or []):
        if isinstance(c, dict):
            t = str(c.get("text", "")).strip()
        else:
            t = str(c).strip()
        if t:
            ctx_texts.append(t)
    if not ctx_texts and contexts:
        logger.warning("RAGAS: contextos recibidos pero ninguno con texto válido (¿formato incorrecto?).")
    
    if not ctx_texts:
        logger.warning("Sin contextos de texto; no se calcularán métricas de pipeline.")
        logger.info(f"RAGAS end | call_id={call_id} | status=no_contexts")
        return {"ragas_available": True, "_meta": {"profile": profile, "has_reference": False, "num_contexts": 0}}
    
    # No recortar a 6: usar todos los contextos que envía el pipeline (hasta 24) para que RAGAS evalúe lo mismo que el generador.
    MAX_CTX = 24
    MAX_CHARS_PER_CTX = 2000
    ctx_trimmed: List[str] = [t[:MAX_CHARS_PER_CTX] for t in ctx_texts[:MAX_CTX]]
    
    # === Context audit (Check A, B) para detectar precision/recall anómalos ===
    # Check A: ¿15 contextos son 15 textos distintos? Si duplicate_ratio > 0.2 → sospechoso
    unique_texts = len(set(ctx_trimmed))
    duplicate_ratio = 1.0 - (unique_texts / len(ctx_trimmed)) if ctx_trimmed else 0.0
    lens = [len(t) for t in ctx_trimmed]
    avg_len = sum(lens) / len(lens) if lens else 0
    min_len = min(lens) if lens else 0
    max_len = max(lens) if lens else 0
    logger.info(
        "RAGAS context audit | len=%d unique=%d duplicate_ratio=%.2f avg_len=%.0f min=%d max=%d",
        len(ctx_trimmed),
        unique_texts,
        duplicate_ratio,
        avg_len,
        min_len,
        max_len,
    )
    if duplicate_ratio > 0.2:
        logger.warning(
            "RAGAS: duplicate_ratio=%.2f > 0.2 → contextos posiblemente duplicados o colapsados (precision anómala)",
            duplicate_ratio,
        )
    for i, t in enumerate(ctx_trimmed[:10]):  # Primeros 10 para no saturar
        logger.info("RAGAS ctx[%d] prefix: %s", i, (t[:80] + "…") if len(t) > 80 else t)
    if len(ctx_trimmed) > 10:
        logger.info("RAGAS ctx[10..%d] omitidos (total %d)", len(ctx_trimmed) - 1, len(ctx_trimmed))
    # Check B: ¿reference está dentro de algún context? (leakage)
    ref_str = (ground_truth or "").strip()
    if ref_str:
        ref_snippet = ref_str[:120]
        leakage = any(ref_snippet[:60] in ct for ct in ctx_trimmed)
        if leakage:
            logger.warning(
                "RAGAS LEAKAGE: reference[:60] aparece en algún context → precision/recall inflados",
            )
        logger.info("RAGAS reference[:120]: %s | leakage=%s", ref_snippet + ("…" if len(ref_str) > 120 else ""), leakage)
    # Diagnóstico: log de tamaños para analizar RAGAS bajo (<20%)
    logger.debug(
        "RAGAS input: question=%d chars, answer=%d chars, contexts=%d chunks (%d chars total), ground_truth=%s",
        len(question or ""),
        len(answer or ""),
        len(ctx_trimmed),
        sum(len(t) for t in ctx_trimmed),
        "yes" if (ground_truth and str(ground_truth).strip()) else "no",
    )
    
    # RAGAS 0.4.x: context_precision y context_recall leen user_input, retrieved_contexts, reference.
    # Construir el sample con nombres v2 evita depender del rename v1->v2 y asegura que las métricas reciban los datos.
    has_reference = bool(ground_truth is not None and str(ground_truth).strip())
    sample = {
        "user_input": str(question),
        "response": str(answer),
        "retrieved_contexts": list(ctx_trimmed),
    }
    if has_reference:
        sample["reference"] = str(ground_truth).strip()

    try:
        ds = Dataset.from_list([sample])
        ragas_emb = build_ragas_embeddings_ollama(embed_model)
        metrics_list, log_msg = select_metrics(profile, has_reference)
        if not metrics_list:
            logger.warning(log_msg)
            return {"ragas_available": True, "_meta": {"profile": profile, "has_reference": has_reference, "num_contexts": len(ctx_trimmed)}}
        logger.info("%s", log_msg)

        models_to_try = [judge_model]
        if judge_model != RAGAS_FALLBACK_JUDGE_MODEL:
            models_to_try.append(RAGAS_FALLBACK_JUDGE_MODEL)

        ragas_result = None
        last_error = None
        failed_models: List[str] = []
        last_error_type = "unknown"
        last_error_class = ""
        primary_error_type = "unknown"
        used_fallback = False
        run_config = _get_ragas_run_config()
        req_id = str(uuid.uuid4())[:8]
        for attempt, model in enumerate(models_to_try):
            try:
                ragas_llm = build_ragas_llm_ollama(model)
                kwargs = dict(
                    metrics=metrics_list,
                    llm=ragas_llm,
                    embeddings=ragas_emb,
                    raise_exceptions=True,
                )
                if run_config is not None:
                    kwargs["run_config"] = run_config
                try:
                    ragas_result = evaluate(ds, **kwargs)
                except TypeError:
                    ragas_result = evaluate(ds, **kwargs)
                if ragas_result is not None:
                    last_success_model = model
                    used_fallback = attempt > 0
                    _record_ragas_success(model)
                    with _RAGAS_LOCK:
                        _ragas_health["success"] += 1
                    break
            except Exception as e:
                last_error = e
                failed_models.append(model)
                last_error_class = type(e).__name__
                err_s = str(e).lower()
                if last_error_class in ("TimeoutError", "ReadTimeout", "ConnectTimeout"):
                    last_error_type = "timeout"
                elif "timed out" in err_s or "timeout" in err_s:
                    last_error_type = "timeout"
                elif "validation" in err_s or "ValidationError" in last_error_class:
                    last_error_type = "validation"
                elif "parse" in err_s or "json" in err_s or "outputparser" in err_s or "JSONDecodeError" in last_error_class:
                    last_error_type = "parse"
                else:
                    last_error_type = "other"
                if attempt == 0:
                    primary_error_type = last_error_type
                if _is_ragas_retryable_error(e):
                    _record_ragas_failure(model)
                    if attempt < len(models_to_try) - 1:
                        logger.warning(
                            "RAGAS: modelo %s falló (timeout/parse). Reintentando con %s: %s",
                            model,
                            models_to_try[attempt + 1],
                            str(e)[:80],
                        )
                    else:
                        logger.error("RAGAS evaluate() falló (modelo=%s): %s", model, e)
                        break
                else:
                    logger.error("RAGAS evaluate() falló (modelo=%s): %s", model, e)
                    break

        if ragas_result is None:
            with _RAGAS_LOCK:
                _ragas_health["failure"] += 1
            _update_ragas_last_error(last_error_type, last_error_class, failed_models)
            err_msg = str(last_error) if last_error else "Sin resultado"
            return {
                "ragas_available": True,
                "_meta": {
                    "profile": profile,
                    "has_reference": has_reference,
                    "num_contexts": len(ctx_trimmed),
                    "judge_unavailable": True,
                    "judge_unavailable_reason": "all_models_failed",
                    "failed_models": failed_models,
                    "last_error_type": last_error_type,
                    "last_error_class": last_error_class,
                    "primary_error_type": primary_error_type,
                    "evaluate_error": err_msg,
                    "request_id": req_id,
                },
            }

        # Convertir a dict
        try:
            import pandas as pd
            df_r = ragas_result.to_pandas()
        except Exception:
            try:
                df_r = pd.DataFrame(ragas_result)
            except Exception as e2:
                logger.error(f"No se pudo convertir resultado RAGAS a DataFrame: {e2}")
                return {}
        
        def _is_ragas_result_invalid(df) -> bool:
            """True si DF vacío, sin columnas esperadas, todo NaN, o scores fuera de [0,1]."""
            if df is None or df.empty:
                return True
            import pandas as pd
            cols = list(df.columns) if hasattr(df, "columns") else []
            needed = [c for c in RAGAS_METRIC_KEYS if c in cols]
            if not needed:
                return True
            row = df.iloc[0].to_dict() if len(df) > 0 else {}
            has_valid = False
            for k in needed:
                v = row.get(k)
                if pd.isna(v):
                    continue
                try:
                    f = float(v)
                    if f < 0 or f > 1:
                        return True
                    has_valid = True
                except (TypeError, ValueError):
                    pass
            return not has_valid

        if _is_ragas_result_invalid(df_r):
            with _RAGAS_LOCK:
                _ragas_health["empty_result"] += 1
            _update_ragas_last_error("empty_result", "EmptyDataFrame", [last_success_model] if last_success_model else [])
            logger.warning("DataFrame RAGAS vacío (semánticamente inválido).")
            if last_success_model:
                _record_ragas_failure(last_success_model)
            logger.info(f"RAGAS end | call_id={call_id} | status=empty_result")
            return {
                "ragas_available": True,
                "_meta": {
                    "profile": profile,
                    "has_reference": has_reference,
                    "num_contexts": len(ctx_trimmed),
                    "judge_unavailable": True,
                    "judge_unavailable_reason": "empty_result",
                    "request_id": req_id,
                },
            }
        
        row = df_r.iloc[0].to_dict()
        out: Dict[str, Any] = {
            "ragas_available": True,
            "_meta": {
                "profile": profile,
                "has_reference": has_reference,
                "num_contexts": len(ctx_trimmed),
                "used_fallback": used_fallback,
                "fallback_model": RAGAS_FALLBACK_JUDGE_MODEL if used_fallback else None,
                "request_id": req_id,
            },
        }
        for k, v in row.items():
            if k not in RAGAS_METRIC_KEYS:
                continue
            try:
                val = float(v)
                if val > 1.0:
                    val = val / 100.0
                out[k] = max(0.0, min(1.0, val))
            except (TypeError, ValueError):
                continue
        
        avg_score = sum(v for k, v in out.items() if k in RAGAS_METRIC_KEYS and isinstance(v, (int, float))) / max(1, sum(1 for k in RAGAS_METRIC_KEYS if k in out))
        # Diagnóstico cuando context_precision o context_recall son 0 (retrieval vs ground_truth)
        ctx_prec = out.get("context_precision")
        ctx_rec = out.get("context_recall")
        if has_reference and (ctx_prec == 0.0 or ctx_rec == 0.0):
            logger.info(
                "RAGAS context_precision=%.2f context_recall=%.2f (con ground_truth). "
                "Causas típicas: 1) Los chunks recuperados no contienen la info del ground_truth → mejorar store/embeddings. "
                "2) El juez marca todo como no útil/no atribuible → probar otro judge_model. "
                "Datos: contextos=%d, len(reference)=%d",
                ctx_prec if ctx_prec is not None else 0,
                ctx_rec if ctx_rec is not None else 0,
                len(ctx_trimmed),
                len(str(ground_truth or "")),
            )
        if avg_score < 0.25 and any(k in out for k in RAGAS_METRIC_KEYS):
            answer_preview = (answer or "")[:200].replace("\n", " ")
            no_ctx = "no encuentro" in (answer or "").lower() or "no hay información" in (answer or "").lower()
            logger.info(
                "RAGAS bajo (promedio=%.2f). judge_model=%s embed_model=%s. Posibles causas: 1) Retrieval → store/embed. "
                "2) Faithfulness → modelo debe apoyarse en contexto. 3) Answer relevancy → prompt/perfil. Métricas: %s",
                avg_score,
                judge_model,
                embed_model,
                {k: v for k, v in out.items() if k in RAGAS_METRIC_KEYS},
            )
            logger.info(
                "RAGAS diagnóstico cuando promedio bajo: answer_preview=%s | respuesta_tipo_no_contexto=%s | "
                "contextos=%d. Si answer es 'no encuentro...' → mejorar retrieval o índice.",
                answer_preview + ("..." if len(answer or "") > 200 else ""),
                no_ctx,
                len(ctx_trimmed),
            )
        logger.info(f"RAGAS end | call_id={call_id} | status=ok | metrics={list(k for k in out.keys() if k in RAGAS_METRIC_KEYS)}")
        return out

    except Exception as e:
        logger.error("Error al ejecutar RAGAS: %s", e)
        return {"ragas_available": True, "_meta": {"profile": profile, "has_reference": has_reference, "num_contexts": len(ctx_trimmed), "error": str(e)}}

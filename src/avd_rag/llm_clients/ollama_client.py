from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Union
import urllib.request
import urllib.error

import numpy as np

from avd_rag.config.models import RUNTIME
from avd_rag.utils.logging import get_logger

logger = get_logger(__name__)


def _http_post_json(url: str, payload: Dict[str, Any], timeout_s: int) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url=url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        raise RuntimeError(f"HTTPError {e.code} en {url}. Body={body[:500]}") from e
    except urllib.error.URLError as e:
        # Verificar si es timeout
        if "timed out" in str(e).lower() or isinstance(e.reason, TimeoutError):
            raise TimeoutError(
                f"Timeout ({timeout_s}s) en {url}. "
                f"Ollama puede estar sobrecargado. "
                f"Reduce workers o aumenta AVD_RAG_OLLAMA_TIMEOUT (actual: {timeout_s}s)"
            ) from e
        raise RuntimeError(f"No se pudo conectar a Ollama en {url}. ¿ollama serve está corriendo? ({e})") from e
    except TimeoutError as e:
        raise TimeoutError(
            f"Timeout ({timeout_s}s) en {url}. "
            f"Ollama puede estar sobrecargado. "
            f"Reduce workers o aumenta AVD_RAG_OLLAMA_TIMEOUT (actual: {timeout_s}s)"
        ) from e


def _ensure_2d_float32(x: Any) -> np.ndarray:
    """
    Acepta:
    - list[list[float]]
    - list[float] (vector único)
    - np.ndarray
    Devuelve np.ndarray float32 2D.
    """
    if isinstance(x, np.ndarray):
        arr = x
    else:
        arr = np.array(x, dtype="float32")

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.ndim != 2:
        raise ValueError(f"Embeddings deben ser 2D. Recibido shape={arr.shape}")

    return arr.astype("float32")


def embed_batch_ollama(texts: Sequence[str], model: str) -> np.ndarray:
    """
    Genera embeddings para un batch de textos.
    Retorna np.ndarray shape (len(texts), dim) en float32.
    """
    texts = [("" if t is None else str(t)) for t in texts]
    # evita textos vacíos extremos
    texts = [t if t.strip() else " " for t in texts]

    url = f"{RUNTIME.base_url}/api/embeddings"

    # Ollama embeddings API típicamente acepta "prompt" (string) o algunos builds aceptan "input"
    # Para batch, muchas instalaciones no soportan lista directamente; por robustez hacemos loop.
    vectors: List[np.ndarray] = []
    for t in texts:
        payload = {"model": model, "prompt": t}
        out = _http_post_json(url, payload, timeout_s=RUNTIME.timeout_s)

        # Respuestas posibles:
        # {"embedding":[...]}
        # {"embeddings":[[...]]} (menos común)
        if "embedding" in out:
            vec = out["embedding"]
        elif "embeddings" in out and out["embeddings"]:
            vec = out["embeddings"][0]
        else:
            raise RuntimeError(f"Respuesta inesperada de embeddings: keys={list(out.keys())}")

        vectors.append(_ensure_2d_float32(vec))

    emb = np.vstack(vectors).astype("float32")

    # Validación final
    if emb.shape[0] != len(texts):
        raise RuntimeError(f"Batch embeddings inconsistente: emb.shape={emb.shape}, n_texts={len(texts)}")

    return emb


# Schema JSON para el juez DAMR: structured output más fiable que format="json".
# additionalProperties: false en labels obliga enums válidos; evita keys extra/medio válidos.
# Exportado para uso en llm_judge.ask_judge().
DAMR_JUDGE_SCHEMA = {
    "type": "object",
    "required": ["per_model"],
    "additionalProperties": False,
    "properties": {
        "per_model": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["model", "labels"],
                "additionalProperties": True,  # permite rationale, notes
                "properties": {
                    "model": {"type": "string"},
                    "labels": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "groundedness": {"type": "string", "enum": ["Supported", "Partially_supported", "Unsupported"]},
                            "mistake_identification": {"type": "string", "enum": ["Yes", "To some extent", "No"]},
                            "mistake_location": {"type": "string", "enum": ["Yes", "To some extent", "No"]},
                            "revealing_answer": {"type": "string", "enum": ["Yes_correct", "Yes_incorrect", "No"]},
                            "providing_guidance": {"type": "string", "enum": ["Yes", "To some extent", "No"]},
                            "actionability": {"type": "string", "enum": ["Yes", "To some extent", "No"]},
                            "coherence": {"type": "string", "enum": ["Yes", "To some extent", "No"]},
                            "tutor_tone": {"type": "string", "enum": ["Encouraging", "Neutral", "Offensive"]},
                            "human_likeness": {"type": "string", "enum": ["Yes", "To some extent", "No"]},
                        },
                    },
                    "rationale": {"type": "string"},
                },
            },
        },
    },
}


def chat_ollama(
    prompt: str,
    model: str,
    system: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    max_tokens: Optional[int] = None,
    format: Optional[Union[str, Dict[str, Any]]] = None,
) -> str:
    """
    Generación simple (no streaming) via /api/generate.

    Args:
        format: "json" para JSON mode, o dict con JSON Schema para structured output
                (más fiable; ver docs Ollama). None = salida libre.
    """
    url = f"{RUNTIME.base_url}/api/generate"

    payload: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": float(temperature if temperature is not None else RUNTIME.temperature),
            "top_p": float(top_p if top_p is not None else RUNTIME.top_p),
            "num_predict": int(max_tokens if max_tokens is not None else RUNTIME.max_tokens),
        },
    }
    if system:
        payload["system"] = system
    if format is not None:
        payload["format"] = format

    out = _http_post_json(url, payload, timeout_s=RUNTIME.timeout_s)

    # Respuesta típica: {"response":"..."}
    resp = out.get("response", "")
    if not isinstance(resp, str):
        resp = str(resp)
    return resp

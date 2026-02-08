from __future__ import annotations

from typing import Any, Dict, Optional

from avd_rag.utils.logging import get_logger

logger = get_logger(__name__)

try:
    # Cliente oficial OpenAI v1
    from openai import OpenAI
except Exception:  # pragma: no cover - entorno sin openai instalado
    OpenAI = None  # type: ignore


def _get_openai_client() -> "OpenAI":
    """
    Devuelve cliente OpenAI o lanza error claro si la dependencia/clave no están.

    - Requiere:
      - `pip install openai`
      - variable de entorno OPENAI_API_KEY
    """
    if OpenAI is None:
        raise RuntimeError(
            "El cliente OpenAI no está disponible. "
            "Instala la dependencia con: pip install openai "
            "y define OPENAI_API_KEY en el entorno."
        )
    return OpenAI()


def chat_openai(
    prompt: str,
    model: str,
    system: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    max_tokens: Optional[int] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Wrapper mínimo para Chat Completions de OpenAI, compatible con chat_ollama.

    Args:
        prompt: contenido del usuario.
        model: nombre del modelo OpenAI (ej. "gpt-4.1-mini").
        system: mensaje de sistema opcional.
        temperature, top_p, max_tokens: parámetros de sampling.
        response_format: dict opcional, por ejemplo {"type": "json_object"} para JSON estricto.
    """
    client = _get_openai_client()

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    params: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(temperature) if temperature is not None else 0.0,
    }
    if top_p is not None:
        params["top_p"] = float(top_p)
    if max_tokens is not None:
        params["max_tokens"] = int(max_tokens)
    if response_format is not None:
        params["response_format"] = response_format

    logger.debug("Llamando OpenAI ChatCompletions con modelo=%s", model)
    resp = client.chat.completions.create(**params)
    msg = resp.choices[0].message
    content = msg.content or ""
    if not isinstance(content, str):
        # SDK puede devolver tipos ricos; nos quedamos con string
        content = str(content)
    return content.strip()


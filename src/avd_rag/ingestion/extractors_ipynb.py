"""
Extractor de texto desde Jupyter Notebooks (.ipynb).

Convierte celdas markdown y código a texto plano para chunking/RAG.
Usa solo la biblioteca estándar (json); no requiere nbformat.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from avd_rag.utils.io import is_probably_binary

logger = logging.getLogger(__name__)

# Patrón para imágenes inline base64 en Markdown: ![alt](data:image/...;base64,...)
_RE_INLINE_BASE64_IMG = re.compile(
    r"!\[[^\]]*\]\(data:image/[^;]+;base64,[A-Za-z0-9+/=]+\)",
    re.IGNORECASE,
)


def _strip_inline_base64_images(text: str) -> str:
    """Elimina imágenes base64 incrustadas en Markdown para evitar indexar binarios."""
    return _RE_INLINE_BASE64_IMG.sub("[imagen omitida]", text)


def extract_text_from_ipynb(ipynb_path: Path) -> str:
    """
    Extrae texto plano de un Jupyter Notebook.

    Une markdown y código (source) de todas las celdas en un solo texto.

    Args:
        ipynb_path: Ruta al archivo .ipynb

    Returns:
        Texto extraído (celdas concatenadas con \\n\\n).
        Cadena vacía si falla o no hay contenido.
    """
    ipynb_path = Path(ipynb_path)
    if not ipynb_path.exists():
        logger.warning(f"Notebook no encontrado: {ipynb_path}")
        return ""

    try:
        data = ipynb_path.read_bytes()
        if is_probably_binary(data):
            logger.warning(f"Skipping binary file (fake .ipynb): {ipynb_path}")
            return ""
        raw = data.decode("utf-8", errors="replace")
        nb = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"Notebook JSON inválido: {ipynb_path} — {e}")
        return ""
    except Exception as e:
        logger.warning(f"Error leyendo notebook: {ipynb_path} — {e}")
        return ""

    cells = nb.get("cells") or []
    parts: list[str] = []

    for cell in cells:
        source = cell.get("source")
        if source is None:
            continue
        if isinstance(source, list):
            text = "".join(s for s in source if isinstance(s, str))
        elif isinstance(source, str):
            text = source
        else:
            continue
        text = text.strip()
        if not text:
            continue
        # Eliminar imágenes base64 inline para no indexar binarios
        text = _strip_inline_base64_images(text)
        text = text.strip()
        if text:
            parts.append(text)

    result = "\n\n".join(parts).strip()
    return result

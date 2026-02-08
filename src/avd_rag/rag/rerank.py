"""
Rerank y expansión de contextos para mejorar recall sin re-indexar.

- keyword_rerank: bonifica chunks que contienen términos de la pregunta (Colab, notebook, etc.).
- neighbor_expand: para los top k_final chunks, añade ±1 chunk del mismo documento (path) y deduplica.
"""
from __future__ import annotations

import re
from typing import Dict, Any, List, Tuple

from avd_rag.utils.logging import get_logger

logger = get_logger(__name__)

# Bonificación por término (case-insensitive). Sumar al score denso y reordenar.
_KEYWORD_BONUS: List[Tuple[str, float]] = [
    ("colab", 0.15),
    ("colaboratory", 0.15),
    ("notebook", 0.10),
    ("jupyter", 0.10),
    ("nube", 0.05),
    ("gpu", 0.05),
    ("tpu", 0.05),
    ("drive", 0.05),
    ("google colab", 0.15),
]


def _chunk_text(c: Dict[str, Any]) -> str:
    """Texto del chunk para buscar keywords."""
    t = (c.get("text") or "").strip()
    if t:
        return t
    return str(c).strip()


def _keyword_bonus(text: str, query: str) -> float:
    """Bonificación por aparición de términos (query + lista fija)."""
    if not text:
        return 0.0
    combined = (query + " " + text).lower()
    bonus = 0.0
    for keyword, score in _KEYWORD_BONUS:
        if keyword in combined:
            bonus += score
    return min(bonus, 0.5)  # cap para no dominar sobre el score denso


def keyword_rerank(
    contexts: List[Dict[str, Any]],
    query: str,
) -> List[Dict[str, Any]]:
    """
    Rerank determinista por keywords: bonifica chunks que contienen términos
    relevantes (colab, notebook, jupyter, nube, gpu, tpu, drive) y reordena por
    (dense_score + bonus).
    """
    if not contexts or not query:
        return list(contexts)

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for c in contexts:
        dense = float(c.get("score", 0.0))
        text = _chunk_text(c)
        bonus = _keyword_bonus(text, query)
        total = dense + bonus
        scored.append((total, c))

    scored.sort(key=lambda x: -x[0])
    out = [c for _, c in scored]
    logger.debug("keyword_rerank: reordenados %d chunks", len(out))
    return out


def _chunk_index_from_id(chunk_id: str) -> int:
    """Extrae el índice numérico del chunk desde chunk_id (ej. a18947ed_00005 -> 5)."""
    if not chunk_id:
        return -1
    m = re.search(r"_(\d+)$", chunk_id.strip())
    if m:
        return int(m.group(1))
    return -1


def neighbor_expand(
    contexts: List[Dict[str, Any]],
    k_final: int = 12,
    max_after_expand: int = 24,
) -> List[Dict[str, Any]]:
    """
    Toma los top k_final chunks; para cada uno, añade el chunk anterior y siguiente
    del mismo path (si están en la lista recuperada) y deduplica. Mejora QA en
    material tipo notebook/manual donde la respuesta está en 00004 o 00006.
    """
    if not contexts:
        return []
    if len(contexts) <= k_final:
        return list(contexts)

    # Por path: lista de (chunk_index, item) ordenada por chunk_index
    by_path: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for c in contexts:
        path = (c.get("path") or c.get("source") or "").strip()
        if not path:
            path = "__unknown__"
        idx = _chunk_index_from_id(c.get("chunk_id") or "")
        by_path.setdefault(path, []).append((idx, c))

    for path in by_path:
        by_path[path].sort(key=lambda x: x[0])

    selected = contexts[:k_final]
    seen_ids: set = set()
    result: List[Dict[str, Any]] = []

    for c in selected:
        cid = c.get("chunk_id") or id(c)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        result.append(c)

        path = (c.get("path") or c.get("source") or "").strip() or "__unknown__"
        entries = by_path.get(path, [])
        if not entries:
            continue
        current_idx = _chunk_index_from_id(c.get("chunk_id") or "")
        indices = [e[0] for e in entries]
        try:
            pos = indices.index(current_idx)
        except ValueError:
            continue
        # Añadir vecino anterior
        if pos > 0:
            _, prev_c = entries[pos - 1]
            pid = prev_c.get("chunk_id") or id(prev_c)
            if pid not in seen_ids:
                seen_ids.add(pid)
                result.append(prev_c)
        # Añadir vecino siguiente
        if pos < len(entries) - 1:
            _, next_c = entries[pos + 1]
            nid = next_c.get("chunk_id") or id(next_c)
            if nid not in seen_ids:
                seen_ids.add(nid)
                result.append(next_c)

    if len(result) > max_after_expand:
        result = result[:max_after_expand]
    if len(result) > k_final:
        logger.debug("neighbor_expand: %d -> %d chunks (k_final=%d)", k_final, len(result), k_final)
    return result

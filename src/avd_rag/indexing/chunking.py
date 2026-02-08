from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional, Iterable, Tuple
import re

from avd_rag.utils.io import read_text_safely
from avd_rag.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ChunkingConfig:
    chunk_chars: int = 1200
    overlap_chars: int = 200
    min_chunk_chars: int = 200
    separators: Tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


def _normalize_ws(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_by_sep(text: str, sep: str) -> List[str]:
    """
    Divide por separador. Para separadores NO-newline, reinyecta el separador
    al final de cada fragmento (excepto el último) para conservar puntuación/contexto.
    """
    if sep == "":
        return [text]

    parts = text.split(sep)

    out: List[str] = []
    if sep in ("\n\n", "\n"):
        # Para newlines, normalmente no hace falta reinyectar; lo empaquetamos luego con \n\n.
        for p in parts:
            p = p.strip()
            if p:
                out.append(p)
        return out

    # Para separadores como ". " o " ", reinyecta sep al final (excepto último)
    for i, p in enumerate(parts):
        p = p.strip()
        if not p:
            continue
        if i < len(parts) - 1:
            p = p + sep  # reinyecta
        out.append(p)
    return out


def _recursive_split(text: str, seps: Tuple[str, ...]) -> List[str]:
    text = text.strip()
    if not text:
        return []
    if len(seps) == 0:
        return [text]

    sep = seps[0]
    parts = _split_by_sep(text, sep)

    if len(parts) == 1:
        return _recursive_split(text, seps[1:])

    out: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) > 3000 and len(seps) > 1:
            out.extend(_recursive_split(p, seps[1:]))
        else:
            out.append(p)
    return out


def chunk_text(text: str, cfg: ChunkingConfig) -> List[str]:
    text = _normalize_ws(text)
    if not text:
        return []

    pieces = _recursive_split(text, cfg.separators)

    chunks: List[str] = []
    current: List[str] = []
    cur_len = 0

    def flush():
        nonlocal current, cur_len
        if not current:
            return
        joined = "\n\n".join(current).strip()
        if len(joined) >= cfg.min_chunk_chars:
            chunks.append(joined)
        current = []
        cur_len = 0

    for p in pieces:
        if not p:
            continue

        # Pieza gigante: ventana forzada con overlap REAL
        if len(p) > cfg.chunk_chars * 2:
            flush()
            start = 0
            n = len(p)
            step_guard = 0
            while start < n:
                end = min(n, start + cfg.chunk_chars)
                sub = p[start:end].strip()
                if len(sub) >= cfg.min_chunk_chars:
                    chunks.append(sub)

                if end >= n:
                    break

                # overlap real
                next_start = end - max(cfg.overlap_chars, 0)
                # Evita no-advance (loop infinito) si overlap >= chunk_chars
                if next_start <= start:
                    next_start = end
                start = next_start

                step_guard += 1
                if step_guard > 1_000_000:
                    raise RuntimeError("Loop de chunking: revisa chunk_chars/overlap_chars")
            continue

        # Empaquetado normal
        if cur_len + len(p) + 2 <= cfg.chunk_chars:
            current.append(p)
            cur_len += len(p) + 2
        else:
            flush()
            current.append(p)
            cur_len = len(p)

    flush()

    # Overlap entre chunks empaquetados: añade tail del chunk anterior
    if cfg.overlap_chars > 0 and len(chunks) > 1:
        overlapped: List[str] = []
        prev = ""
        for i, ch in enumerate(chunks):
            if i == 0:
                overlapped.append(ch)
            else:
                tail = prev[-cfg.overlap_chars:] if prev else ""
                merged = (tail + "\n\n" + ch).strip() if tail else ch
                overlapped.append(merged)
            prev = ch
        chunks = overlapped

    return chunks


def build_chunks_for_file(out_txt_path: Path, cfg: ChunkingConfig) -> List[str]:
    text = read_text_safely(out_txt_path)
    return chunk_text(text, cfg)


# Sufijos de directorios a excluir (carpetas *_files contienen assets web, no contenido útil)
_EXCLUDE_DIR_SUFFIXES: tuple = ("_files",)

# Patrón para detectar contenido base64/binario (más de 50 chars alfanuméricos+/= sin espacios)
_RE_BASE64_BLOCK = re.compile(r"[A-Za-z0-9+/=]{50,}")

# Palanca #1: no indexar chunks que son boilerplate (Créditos, plantillas, instrucciones genéricas).
# Contaminan el top-k y bajan context_precision. Lista de subcadenas (case-insensitive).
_BOILERPLATE_MARKERS: Tuple[str, ...] = (
    "## **créditos**",
    "**créditos**",
    "* **profesor:**",
    "---ingrese su código---",
    "ingrese su código",
    "---**ingrese su respuesta**---",
    "ingrese su respuesta",
    "# ---ingrese su código---",
    "rúbrica de evaluación",
    "criterios de evaluación",
    "tabla de contenidos",
    "tabla de contenido",
)


def _section_from_chunk(chunk_text: str) -> str:
    """Detecta sección del chunk por primera línea tipo Markdown (## o #)."""
    if not chunk_text:
        return ""
    first_line = chunk_text.strip().split("\n")[0].strip()
    if not first_line:
        return ""
    if first_line.startswith("###"):
        return first_line.lstrip("#").strip()[:120]
    if first_line.startswith("##"):
        return first_line.lstrip("#").strip()[:120]
    if first_line.startswith("#"):
        return first_line.lstrip("#").strip()[:120]
    return ""


def _text_for_embedding(chunk_text: str, title: str, path: str, rel_path: str) -> str:
    """
    Prepend de metadata semántica al chunk para que el embedding capture
    de qué documento/sección viene (mejora ranking sin cambiar el índice).
    Formato: [TITLE] ... [PATH] ... [SECTION] ... [CHUNK] contenido
    """
    section = _section_from_chunk(chunk_text)
    parts = [
        f"[TITLE] {title}",
        f"[PATH] {rel_path or path}",
    ]
    if section:
        parts.append(f"[SECTION] {section}")
    parts.append("[CHUNK]")
    prefix = "\n".join(parts) + "\n\n"
    return prefix + (chunk_text or "").strip()


def is_boilerplate_chunk(text: str) -> bool:
    """
    True si el chunk es mayormente boilerplate (créditos, plantillas, instrucciones genéricas).
    Esos chunks no se indexan para evitar que contaminen el retrieval (context_precision ~0).
    """
    if not text or len(text.strip()) < 50:
        return False
    t = text.lower().strip()
    # Si una porción grande del chunk son marcadores de boilerplate, descartar
    matches = sum(1 for m in _BOILERPLATE_MARKERS if m in t)
    if matches >= 2:
        return True
    # Un solo marcador muy dominante: si las primeras líneas son créditos/ingrese su código
    first_200 = t[:200]
    if any(m in first_200 for m in ("créditos", "ingrese su código", "ingrese su respuesta", "* **profesor:**")):
        # Solo considerar boilerplate si además el chunk es corto o repetitivo
        if len(t) < 600 or matches >= 1:
            return True
    return False


def _is_excluded_path(path: Path) -> bool:
    """Verifica si el path está en un directorio excluido."""
    if not _EXCLUDE_DIR_SUFFIXES:
        return False
    return any(part.endswith(suf) for part in path.parts for suf in _EXCLUDE_DIR_SUFFIXES)


def build_docs_json_records(
    df_index_rows: Iterable[Dict[str, Any]],
    cfg: ChunkingConfig,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    excluded_count = 0
    boilerplate_skipped = 0
    for row in df_index_rows:
        val = row.get("out_txt")
        out_txt = "" if val is None else str(val)
        out_txt = "" if out_txt.lower() == "nan" else out_txt
        out_txt = out_txt.strip()

        if not out_txt:
            continue

        out_txt_path = Path(out_txt)
        
        if _is_excluded_path(out_txt_path):
            excluded_count += 1
            continue

        if not out_txt_path.exists():
            logger.warning(f"out_txt no existe: {out_txt_path}")
            continue

        doc_id = str(row.get("doc_id") or "").strip()
        kind = str(row.get("kind") or "").strip()
        source = str(row.get("source") or "").strip()
        rel_path = str(row.get("rel_path") or "").strip()

        # Extraer título: del source si existe, sino del out_txt_path
        if source:
            try:
                title = Path(source).stem
            except Exception:
                title = out_txt_path.stem
        else:
            title = out_txt_path.stem

        chunks = build_chunks_for_file(out_txt_path, cfg)
        if not chunks:
            logger.warning(f"Sin chunks: {out_txt_path}")
            continue

        for i, ch in enumerate(chunks):
            # Saltar chunks que parecen base64/binario (contaminación del corpus)
            if _RE_BASE64_BLOCK.search(ch):
                logger.debug(f"Chunk {i} de {out_txt_path} parece base64, omitido")
                continue
            # Palanca #1: no indexar boilerplate (Créditos, INGRESE SU CÓDIGO, etc.) → mejora context_precision
            if is_boilerplate_chunk(ch):
                boilerplate_skipped += 1
                logger.debug(f"Chunk {i} de {out_txt_path} marcado como boilerplate, omitido")
                continue
            # Palanca D: texto embebido incluye [TITLE][PATH][SECTION][CHUNK] para mejor ranking (requiere re-indexar)
            text_to_embed = _text_for_embedding(ch, title, str(out_txt_path), rel_path)
            records.append({
                "doc_id": doc_id,
                "chunk_index": i,
                "chunk_id": f"{doc_id[:8]}_{i:05d}",
                "kind": kind,
                "source": source,
                "rel_path": rel_path,
                "out_txt": str(out_txt_path),
                "path": str(out_txt_path),  # path es el archivo procesado (out_txt)
                "title": title,  # título extraído del source o out_txt
                "text": text_to_embed,
            })
    
    if excluded_count > 0:
        logger.info(f"Excluidos {excluded_count} archivos por sufijo de directorio")
    if boilerplate_skipped > 0:
        logger.info(f"Palanca #1: {boilerplate_skipped} chunks boilerplate no indexados (Créditos/INGRESE SU CÓDIGO/…)")

    return records

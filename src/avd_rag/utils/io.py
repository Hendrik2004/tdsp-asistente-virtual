from __future__ import annotations

import json
import string
from pathlib import Path
from typing import Any, Dict, Optional

PRINTABLE = set(bytes(string.printable, "ascii"))


def is_probably_binary(data: bytes, sample: int = 4096, threshold: float = 0.30) -> bool:
    """
    Detecta si los bytes parecen binarios (no texto legible).

    Regla: null bytes o >threshold de caracteres no imprimibles → binario.
    """
    chunk = data[:sample]
    if b"\x00" in chunk:
        return True
    if not chunk:
        return False
    non_printable = sum(b not in PRINTABLE for b in chunk)
    return (non_printable / len(chunk)) > threshold


def ensure_dir(path: Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def ensure_parent(path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def safe_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """
    Escritura segura: asegura carpeta padre y evita errores por None.
    """
    ensure_parent(path)
    if text is None:
        text = ""
    path.write_text(text, encoding=encoding, errors="ignore")


def write_json(path: Path, obj: Dict[str, Any], encoding: str = "utf-8") -> None:
    ensure_parent(path)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding=encoding)


def read_text_safely(
    path: Path,
    encodings=("utf-8", "utf-8-sig", "latin-1", "cp1252"),
    skip_binary: bool = True,
) -> str:
    """
    Lee texto con fallback de encodings.
    Si skip_binary=True (default), devuelve "" cuando el archivo parece binario.
    """
    path = Path(path)
    if not path.exists():
        return ""
    if skip_binary:
        try:
            data = path.read_bytes()
            if is_probably_binary(data):
                return ""
        except Exception:
            pass
    for enc in encodings:
        try:
            return path.read_text(encoding=enc, errors="strict")
        except Exception:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def read_json_safely(path: Path, encodings=("utf-8", "utf-8-sig", "latin-1", "cp1252")) -> Any:
    """
    Lee JSON con fallback de encodings.
    """
    path = Path(path)
    for enc in encodings:
        try:
            with open(path, "r", encoding=enc) as f:
                return json.load(f)
        except Exception:
            continue
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return json.load(f)


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """
    escribe a .tmp y luego reemplaza.
    """
    ensure_parent(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text or "", encoding=encoding, errors="ignore")
    tmp.replace(path)

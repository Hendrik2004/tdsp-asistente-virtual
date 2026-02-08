from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional


_DEFAULT_FMT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
_DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def configure_logging(
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    fmt: str = _DEFAULT_FMT,
    datefmt: str = _DEFAULT_DATEFMT,
) -> None:
    """
    Configura logging de forma idempotente.
    - Consola siempre
    - Archivo opcional
    """
    root = logging.getLogger()
    if getattr(root, "_avd_rag_configured", False):
        return

    root.setLevel(level)

    # Handler consola
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    root.addHandler(ch)

    # Handler archivo (opcional)
    if log_file is not None:
        log_file = Path(log_file)
        _ensure_dir(log_file.parent)
        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
        root.addHandler(fh)

    root._avd_rag_configured = True  # marca idempotente


def get_logger(name: str, level: int = logging.INFO, log_file: Optional[Path] = None) -> logging.Logger:
    """
    Devuelve un logger listo para usar. Si no existe configuración previa, la crea.
    """
    # Si el usuario define AVD_RAG_LOG_FILE, lo respetamos
    env_log_file = os.getenv("AVD_RAG_LOG_FILE")
    if log_file is None and env_log_file:
        log_file = Path(env_log_file)

    configure_logging(level=level, log_file=log_file)
    return logging.getLogger(name)

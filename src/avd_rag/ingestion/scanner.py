from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Iterable, Set, List


EXCLUDE_DIR_NAMES_DEFAULT = {
    ".ipynb_checkpoints",
    "__pycache__",
}

# Sufijos de directorios a excluir (carpetas *_files contienen assets web, no contenido educativo útil)
EXCLUDE_DIR_SUFFIXES: tuple = ("_files",)


@dataclass(frozen=True)
class FileItem:
    source_path: Path
    rel_path: Path
    kind: str  # pdf/txt/md/py/ipynb/other
    week: Optional[str] = None


def infer_week_from_path(rel_path: Path) -> Optional[str]:
    # Ej: raw/SEMANA I/archivo.pdf -> "SEMANA I"
    parts = [p.upper() for p in rel_path.parts]
    for p in parts:
        if p.startswith("SEMANA"):
            return p
    return None


def iter_files(
    input_root: Path,
    exclude_dir_names: Optional[Set[str]] = None,
    include_exts: Optional[Set[str]] = None,
    exclude_dir_suffixes: Optional[tuple] = None,
) -> Iterator[FileItem]:
    input_root = Path(input_root)
    exclude_dir_names = exclude_dir_names or set(EXCLUDE_DIR_NAMES_DEFAULT)
    exclude_dir_suffixes = exclude_dir_suffixes or EXCLUDE_DIR_SUFFIXES
    include_exts = {e.lower() for e in include_exts} if include_exts else None

    for p in input_root.rglob("*"):
        if p.is_dir():
            continue

        # excluir si cualquier parte del path está en el set
        if any(part in exclude_dir_names for part in p.parts):
            continue

        if exclude_dir_suffixes and any(part.endswith(suf) for part in p.parts for suf in exclude_dir_suffixes):
            continue

        if include_exts is not None and p.suffix.lower() not in include_exts:
            continue

        rel = p.relative_to(input_root)
        suf = p.suffix.lower()

        if suf == ".pdf":
            kind = "pdf"
        elif suf == ".txt":
            kind = "txt"
        elif suf == ".md":
            kind = "md"
        elif suf == ".ipynb":
            kind = "ipynb"
        elif suf == ".html":
            kind = "html"
        elif suf == ".csv":
            kind = "csv"
        else:
            kind = "other"

        yield FileItem(
            source_path=p,
            rel_path=rel,
            kind=kind,
            week=infer_week_from_path(rel),
        )


def scan_documents(
    root: Path,
    exclude_dir_names: Optional[Set[str]] = None,
    include_exts: Optional[Set[str]] = None,
    exclude_dir_suffixes: Optional[tuple] = None,
) -> List[Path]:
    """
    API  para el index_builder: devuelve Paths de archivos detectados.
    Las carpetas *_files ya no se excluyen (contienen contenido educativo de exportaciones web).
    """
    return [fi.source_path for fi in iter_files(
        root,
        exclude_dir_names=exclude_dir_names,
        include_exts=include_exts,
        exclude_dir_suffixes=exclude_dir_suffixes,
    )]

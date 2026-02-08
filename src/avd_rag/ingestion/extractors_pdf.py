"""
PDF Extractors
==============

Responsabilidad:
- Extraer texto plano desde archivos PDF
- Proveer múltiples backends con fallback
- Retornar texto limpio y normalizado para el pipeline RAG

Uso típico:
    from ingestion.extractors_pdf import extract_text_from_pdf

    text = extract_text_from_pdf("archivo.pdf")

Dependencias opcionales:
- pypdf
- pdfplumber
- pymupdf (fitz)

Este módulo NO hace chunking ni embeddings.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, List

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Utilidades básicas
# ---------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Limpieza mínima y segura para texto extraído."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = text.replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


# ---------------------------------------------------------------------
# Extractores individuales
# ---------------------------------------------------------------------

def _extract_with_pypdf(pdf_path: Path) -> Optional[str]:
    try:
        from pypdf import PdfReader
    except Exception:
        return None

    try:
        reader = PdfReader(str(pdf_path))
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return _clean_text("\n\n".join(pages))
    except Exception as e:
        logger.debug(f"pypdf failed for {pdf_path}: {e}")
        return None


def _extract_with_pdfplumber(pdf_path: Path) -> Optional[str]:
    try:
        import pdfplumber
    except Exception:
        return None

    try:
        pages = []
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        return _clean_text("\n\n".join(pages))
    except Exception as e:
        logger.debug(f"pdfplumber failed for {pdf_path}: {e}")
        return None


def _extract_with_pymupdf(pdf_path: Path) -> Optional[str]:
    try:
        import fitz  # PyMuPDF
    except Exception:
        return None

    try:
        doc = fitz.open(str(pdf_path))
        pages = []
        for page in doc:
            pages.append(page.get_text())
        doc.close()
        return _clean_text("\n\n".join(pages))
    except Exception as e:
        logger.debug(f"PyMuPDF failed for {pdf_path}: {e}")
        return None


# ---------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------

def extract_text_from_pdf(
    pdf_path: str | Path,
    preferred_backend: Optional[str] = None,
) -> str:
    """
    Extrae texto desde un PDF usando backends en cascada.

    Parámetros
    ----------
    pdf_path : str | Path
        Ruta al archivo PDF.
    preferred_backend : {"pypdf", "pdfplumber", "pymupdf"} | None
        Backend preferido. Si falla, se usan los demás como fallback.

    Retorna
    -------
    str
        Texto extraído (puede ser cadena vacía si falla todo).
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF no encontrado: {pdf_path}")

    backends = {
        "pypdf": _extract_with_pypdf,
        "pdfplumber": _extract_with_pdfplumber,
        "pymupdf": _extract_with_pymupdf,
    }

    order: List[str]
    if preferred_backend:
        order = [preferred_backend] + [
            b for b in backends if b != preferred_backend
        ]
    else:
        # Orden empírico recomendado
        order = ["pdfplumber", "pymupdf", "pypdf"]

    for backend in order:
        extractor = backends.get(backend)
        if extractor is None:
            continue

        logger.info(f"Extrayendo PDF con backend={backend}: {pdf_path.name}")
        text = extractor(pdf_path)
        if text and len(text.strip()) > 50:
            return text

    logger.warning(f"No se pudo extraer texto útil del PDF: {pdf_path}")
    return ""


# ---------------------------------------------------------------------
# Extracción batch (opcional)
# ---------------------------------------------------------------------

def extract_pdfs_in_folder(
    folder: str | Path,
    suffix: str = ".pdf",
) -> dict[str, str]:
    """
    Extrae texto de todos los PDFs en una carpeta.

    Retorna un dict:
        { "archivo.pdf": "texto extraído", ... }
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(folder)

    results = {}
    for pdf in folder.glob(f"*{suffix}"):
        try:
            results[pdf.name] = extract_text_from_pdf(pdf)
        except Exception as e:
            logger.error(f"Error extrayendo {pdf}: {e}")
            results[pdf.name] = ""

    return results

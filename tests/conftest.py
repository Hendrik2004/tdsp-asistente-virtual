"""
Configuración de pytest para el proyecto avd-rag.

Añade src/ al path de importación para que avd_rag se encuentre
cuando pytest no soporta pythonpath en pyproject.toml (pytest < 8).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Raíz del proyecto (donde está pyproject.toml)
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

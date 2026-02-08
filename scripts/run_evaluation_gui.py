"""
Script para ejecutar la GUI de evaluación y comparación de modelos.
"""

import sys
from pathlib import Path

# Agregar src al path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from avd_rag.gui.evaluation_window import main

if __name__ == "__main__":
    main()

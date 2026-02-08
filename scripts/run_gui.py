"""
Script para ejecutar la interfaz gráfica del asistente virtual.
"""

import sys
from pathlib import Path

# Agregar src al path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from avd_rag.gui import main

if __name__ == "__main__":
    main()

"""
Script de inicio rápido para probar el sistema RAG.
"""

import sys
from pathlib import Path

# Agregar src al path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from avd_rag.rag import rag_query
from avd_rag.config.models import GEN_MODEL_DEFAULT
from avd_rag.utils.logging import configure_logging, get_logger

configure_logging(level=20)  # INFO
logger = get_logger("quick_start")


def main():
    """Ejemplo rápido de uso del sistema RAG."""
    
    print("=" * 60)
    print("Asistente Virtual Educativo - Inicio Rápido")
    print("=" * 60)
    print()
    
    # Pregunta de ejemplo
    question = "¿Qué es la correlación y cómo se diferencia de la causalidad?"
    
    print(f"Pregunta: {question}")
    print()
    print("Procesando...")
    print()
    
    try:
        result = rag_query(
            query=question,
            model=GEN_MODEL_DEFAULT,
            k=6,
            profile="tutor"
        )
        
        print("=" * 60)
        print("RESPUESTA:")
        print("=" * 60)
        print(result["styled_answer"])
        print()
        
        print("=" * 60)
        print("INFORMACIÓN:")
        print("=" * 60)
        print(f"Modelo: {result['model']}")
        print(f"Perfil: {result['profile']}")
        print(f"Tiempo: {result['elapsed_sec']:.2f}s")
        print(f"Contextos recuperados: {len(result['context'])}")
        print()
        
        if result.get("context"):
            print("Contextos utilizados:")
            for i, ctx in enumerate(result["context"][:3], 1):
                print(f"  {i}. {ctx.get('title', 'Unknown')} (score: {ctx.get('score', 0):.3f})")
        
        print()
        print("=" * 60)
        print("Prueba completada exitosamente")
        print("=" * 60)
        
    except Exception as e:
        logger.exception(f"Error: {e}")
        print()
        print("=" * 60)
        print("ERROR: Error al procesar la pregunta")
        print("=" * 60)
        print(f"Detalle: {e}")
        print()
        print("Asegúrate de que:")
        print("  1. Ollama esté corriendo (ollama serve)")
        print("  2. Los modelos estén instalados (ollama pull nomic-embed-text, ollama pull mistral-nemo:latest)")
        print("  3. El índice y store estén construidos (python scripts/preprocessing/main.py)")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

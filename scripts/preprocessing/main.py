"""
Script de preprocesamiento de datos.
Ejecuta la construcción del índice y el store RAG.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Agregar src al path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from avd_rag.utils.logging import get_logger, configure_logging
from avd_rag.indexing.index_builder import build_index, IndexBuilderConfig
from avd_rag.indexing.store_builder import build_store, StoreBuilderConfig, clean_store
from avd_rag.indexing.chunking import ChunkingConfig

logger = get_logger("scripts.preprocessing")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TDSP | Preprocessing (build index + store)"
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Saltar construcción de índice (usar existente)"
    )
    parser.add_argument(
        "--skip-store",
        action="store_true",
        help="Saltar construcción de store (usar existente)"
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Forzar rebuild completo"
    )
    parser.add_argument(
        "--clean-index",
        action="store_true",
        help="Borrar store (FAISS, docs.json, embeddings.npy) antes de reconstruir"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescribir outputs existentes en index"
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=1200,
        help="Tamaño objetivo de chunk en caracteres"
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=200,
        help="Solapamiento en caracteres"
    )
    parser.add_argument(
        "--min-chunk-chars",
        type=int,
        default=200,
        help="Mínimo de chars por chunk"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size para embeddings"
    )
    args = parser.parse_args()
    
    configure_logging(level=20)  # INFO
    
    # 1) Build Index
    if not args.skip_index:
        logger.info("=" * 60)
        logger.info("PASO 1: Construyendo índice (index_corpus.csv)")
        logger.info("=" * 60)
        
        index_cfg = IndexBuilderConfig(
            overwrite_outputs=bool(args.overwrite),
        )
        
        try:
            index_path = build_index(index_cfg)
            logger.info(f"Indice construido: {index_path}")
        except Exception as e:
            logger.exception(f"Error construyendo índice: {e}")
            return 1
    else:
        logger.info("Saltando construcción de índice (--skip-index)")
    
    # 2) Build Store
    if not args.skip_store:
        if args.clean_index:
            logger.info("Limpiando store RAG (--clean-index)")
            clean_store()

        logger.info("=" * 60)
        logger.info("PASO 2: Construyendo store RAG (docs.json + embeddings + índice)")
        logger.info("=" * 60)

        chunk_cfg = ChunkingConfig(
            chunk_chars=int(args.chunk_chars),
            overlap_chars=int(args.overlap_chars),
            min_chunk_chars=int(args.min_chunk_chars),
        )
        
        store_cfg = StoreBuilderConfig(
            chunking=chunk_cfg,
            batch_size=int(args.batch_size),
        )
        
        try:
            store_dir = build_store(cfg=store_cfg, force_rebuild=bool(args.force_rebuild))
            logger.info(f"Store construido: {store_dir}")
        except Exception as e:
            logger.exception(f"Error construyendo store: {e}")
            return 1
    else:
        logger.info("Saltando construcción de store (--skip-store)")
    
    logger.info("=" * 60)
    logger.info("Preprocesamiento completado")
    logger.info("=" * 60)
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse

from avd_rag.utils.logging import get_logger
from avd_rag.indexing.store_builder import build_store, StoreBuilderConfig
from avd_rag.indexing.chunking import ChunkingConfig

logger = get_logger("scripts.build_store")


def main() -> int:
    parser = argparse.ArgumentParser(description="TDSP | Build Store (docs.json + embeddings.npy + vector index)")
    parser.add_argument("--force", action="store_true", help="Forzar rebuild completo del store")
    parser.add_argument("--chunk-chars", type=int, default=1200, help="Tamaño objetivo de chunk en caracteres")
    parser.add_argument("--overlap-chars", type=int, default=200, help="Solapamiento en caracteres")
    parser.add_argument("--min-chunk-chars", type=int, default=200, help="Mínimo de chars por chunk")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size embeddings")
    parser.add_argument("--no-l2", action="store_true", help="No aplicar L2 normalize a embeddings")
    args = parser.parse_args()

    chunk_cfg = ChunkingConfig(
        chunk_chars=int(args.chunk_chars),
        overlap_chars=int(args.overlap_chars),
        min_chunk_chars=int(args.min_chunk_chars),
    )

    store_cfg = StoreBuilderConfig(
        chunking=chunk_cfg,
        batch_size=int(args.batch_size),
        normalize_l2=not bool(args.no_l2),
    )

    store_dir = build_store(cfg=store_cfg, force_rebuild=bool(args.force))
    logger.info(f"OK | store -> {store_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

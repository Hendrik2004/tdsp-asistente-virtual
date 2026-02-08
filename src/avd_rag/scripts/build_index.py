from __future__ import annotations

import argparse
from pathlib import Path

from avd_rag.utils.logging import get_logger
from avd_rag.indexing.index_builder import build_index, IndexBuilderConfig

logger = get_logger("scripts.build_index")


def main() -> int:
    parser = argparse.ArgumentParser(description="TDSP | Build Index (ingesta + index_corpus.csv + manifest)")
    parser.add_argument("--overwrite", action="store_true", help="Sobrescribir outputs existentes")
    parser.add_argument("--min-pdf-chars", type=int, default=50, help="Mínimo de chars extraídos para considerar PDF 'útil'")
    parser.add_argument("--no-md", action="store_true", help="No generar .md (solo .txt)")
    args = parser.parse_args()

    cfg = IndexBuilderConfig(
        overwrite_outputs=bool(args.overwrite),
        min_text_chars_pdf=int(args.min_pdf_chars),
        write_markdown=not bool(args.no_md),
    )

    index_path = build_index(cfg)
    logger.info(f"OK | index_corpus.csv -> {index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

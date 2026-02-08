from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# Se debe ajustar si se presentan cambios de máquina/ruta.
# Layout esperado: data/raw (origen) → data/interim/prepared, text_ready (salidas) →
# data/processed/index_corpus.csv (índice) → data/processed/rag_store (store RAG).
PROJECT_ROOT = Path(r"C:\tdsp_Asistente_Virtual")

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_INTERIM = DATA_DIR / "interim"
DATA_PROCESSED = DATA_DIR / "processed"

# Subcarpetas de ingestión
INTERIM_PREPARED = DATA_INTERIM / "prepared"
INTERIM_TEXTREADY = DATA_INTERIM / "text_ready"

# Salidas principales TDSP
INDEX_CSV = DATA_PROCESSED / "index_corpus.csv"
MANIFEST_JSONL = DATA_INTERIM / "manifest.jsonl"

# Store RAG (se versiona por modelo de embeddings)
RAG_STORE_ROOT = DATA_PROCESSED / "rag_store"


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_dir: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    prepared_dir: Path
    text_ready_dir: Path
    index_corpus_csv: Path
    manifest_path: Path
    rag_store_root: Path


def get_paths() -> Paths:
    return Paths(
        project_root=PROJECT_ROOT,
        data_dir=DATA_DIR,
        raw_dir=DATA_RAW,
        interim_dir=DATA_INTERIM,
        processed_dir=DATA_PROCESSED,
        prepared_dir=INTERIM_PREPARED,
        text_ready_dir=INTERIM_TEXTREADY,
        index_corpus_csv=INDEX_CSV,
        manifest_path=MANIFEST_JSONL,
        rag_store_root=RAG_STORE_ROOT,
    )

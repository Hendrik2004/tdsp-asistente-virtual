from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from avd_rag.config.paths import get_paths
from avd_rag.utils.io import ensure_dir, write_json, atomic_write_text
from avd_rag.utils.logging import get_logger
from avd_rag.indexing.chunking import ChunkingConfig, build_docs_json_records
from avd_rag.llm_clients.ollama_client import embed_batch_ollama  # Debes tenerlo
from avd_rag.config.models import EMBED_MODEL  # Debes tenerlo

logger = get_logger(__name__)

# Intentar backends
try:
    import faiss  # type: ignore
    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False

try:
    from sklearn.neighbors import NearestNeighbors  # type: ignore
    HAS_SKLEARN = True
except Exception:
    NearestNeighbors = None
    HAS_SKLEARN = False


@dataclass
class StoreBuilderConfig:
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    top_k_default: int = 8

    # FAISS HNSW params
    faiss_M: int = 32
    faiss_efC: int = 128

    # Embeddings
    batch_size: int = 32
    normalize_l2: bool = True  # recomendado si usas inner product


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    eps = 1e-12
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def _store_dir_for_embed_model(rag_store_root: Path, embed_model: str) -> Path:
    safe = embed_model.replace(":", "_").replace("/", "_").replace("\\", "_").strip()
    return rag_store_root / safe


def clean_store() -> None:
    """
    Borra el store RAG actual (FAISS, docs.json, embeddings.npy, sklearn_nn.pkl, meta.json).
    Imprescindible antes de reconstruir desde cero si el índice contenía binarios o datos corruptos.
    """
    paths = get_paths()
    store_dir = _store_dir_for_embed_model(paths.rag_store_root, EMBED_MODEL)
    to_remove = [
        store_dir / "docs.json",
        store_dir / "embeddings.npy",
        store_dir / "faiss.index",
        store_dir / "sklearn_nn.pkl",
        store_dir / "meta.json",
    ]
    for p in to_remove:
        if p.exists():
            try:
                p.unlink()
                logger.info(f"Eliminado: {p}")
            except Exception as e:
                logger.warning(f"No se pudo eliminar {p}: {e}")


def build_store(
    cfg: Optional[StoreBuilderConfig] = None,
    force_rebuild: bool = False,
) -> Path:
    """
    Construye el store RAG versionado por modelo de embeddings:
      processed/rag_store/<embed_model_sanitized>/
        - docs.json
        - embeddings.npy
        - faiss.index (si aplica)
        - sklearn_nn.pkl (si aplica)
        - meta.json
    """
    cfg = cfg or StoreBuilderConfig()
    paths = get_paths()

    index_csv = paths.index_corpus_csv
    rag_store_root = paths.rag_store_root

    if not Path(index_csv).exists():
        raise FileNotFoundError(f"No existe index_corpus.csv: {index_csv}. Ejecuta build_index primero.")

    store_dir = _store_dir_for_embed_model(rag_store_root, EMBED_MODEL)
    ensure_dir(store_dir)

    DOCS_JSON = store_dir / "docs.json"
    EMB_NPY = store_dir / "embeddings.npy"
    FAISS_PATH = store_dir / "faiss.index"
    SKLEARN_PKL = store_dir / "sklearn_nn.pkl"
    META_JSON = store_dir / "meta.json"

    # Diagnóstico store
    has_docs = DOCS_JSON.exists()
    has_emb = EMB_NPY.exists()
    has_faiss = FAISS_PATH.exists()
    has_sk = SKLEARN_PKL.exists()
    has_meta = META_JSON.exists()

    store_complete = has_docs and has_emb and has_meta and (has_faiss or has_sk)

    if (not force_rebuild) and store_complete:
        logger.info("Store ya existe completo. No se reconstruye.")
        return store_dir

    logger.info(f"Construyendo store en: {store_dir}")
    logger.info(f"Backend preferido: FAISS si disponible; fallback a sklearn.")
    logger.info(f"EMBED_MODEL: {EMBED_MODEL}")

    # 1) Leer index_corpus.csv
    df = pd.read_csv(index_csv, encoding="utf-8-sig")
    rows = df.to_dict(orient="records")

    # 2) Construir docs.json (chunks)
    docs = build_docs_json_records(rows, cfg.chunking)
    if not docs:
        raise RuntimeError("No se pudieron construir chunks (docs) desde index_corpus.csv. Revisa out_txt y chunking.")

    # Guardar docs.json (atómico)
    atomic_write_text(DOCS_JSON, json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"docs.json generado: {DOCS_JSON} | chunks={len(docs)}")

    # 3) Embeddings
    texts = [(d.get("text") or "").strip() for d in docs]
    texts = [t for t in texts if t]
    if not texts:
        raise RuntimeError("docs.json no contiene texto utilizable para embeddings.")

    vectors: List[np.ndarray] = []
    B = cfg.batch_size
    for i in range(0, len(texts), B):
        batch = texts[i:i+B]
        vec = embed_batch_ollama(batch, EMBED_MODEL)  # Debe devolver np.ndarray [B, dim]
        if not isinstance(vec, np.ndarray):
            vec = np.array(vec, dtype="float32")
        vec = vec.astype("float32")
        vectors.append(vec)

    emb = np.vstack(vectors).astype("float32")
    if emb.shape[0] != len(docs) or emb.size == 0:
        raise RuntimeError(f"Embeddings inválidos. shape={emb.shape}, docs={len(docs)}")

    if cfg.normalize_l2:
        emb = _l2_normalize_rows(emb).astype("float32")

    np.save(EMB_NPY, emb)
    logger.info(f"embeddings.npy guardado: {EMB_NPY} | shape={emb.shape}")

    # 4) Índice: FAISS -> fallback sklearn
    backend = None
    metric = None

    if HAS_FAISS:
        dim = emb.shape[1]
        try:
            # Inner product si normalizamos (aprox coseno)
            index = faiss.IndexHNSWFlat(dim, cfg.faiss_M, faiss.METRIC_INNER_PRODUCT)
            metric = "ip"
        except TypeError:
            # Algunas builds no soportan el constructor con metric
            index = faiss.IndexHNSWFlat(dim, cfg.faiss_M)
            metric = "l2"

        index.hnsw.efConstruction = int(cfg.faiss_efC)
        index.add(emb.astype("float32"))
        faiss.write_index(index, str(FAISS_PATH))

        backend = "faiss_hnsw"
        logger.info(f"Indice FAISS construido: {FAISS_PATH} | metric={metric}")

        # Limpieza de sklearn si existía
        if SKLEARN_PKL.exists():
            try:
                SKLEARN_PKL.unlink()
            except Exception:
                pass

    else:
        if not HAS_SKLEARN:
            raise RuntimeError("No hay FAISS ni scikit-learn disponibles para construir el índice.")

        # Con embeddings normalizados, cosine es apropiado
        nn = NearestNeighbors(
            n_neighbors=min(cfg.top_k_default, emb.shape[0]),
            metric="cosine",
        ).fit(emb)

        with open(SKLEARN_PKL, "wb") as f:
            pickle.dump(nn, f)

        backend = "sklearn_nn"
        metric = "cosine"
        logger.info(f"Indice sklearn construido: {SKLEARN_PKL} | metric={metric}")

        # Limpieza de faiss si existía
        if FAISS_PATH.exists():
            try:
                FAISS_PATH.unlink()
            except Exception:
                pass

    # 5) Meta
    meta: Dict[str, Any] = {
        "embed_model": EMBED_MODEL,
        "total_chunks": int(emb.shape[0]),
        "dim": int(emb.shape[1]),
        "backend": backend,
        "metric": metric,
        "chunking": {
            "chunk_chars": cfg.chunking.chunk_chars,
            "overlap_chars": cfg.chunking.overlap_chars,
            "min_chunk_chars": cfg.chunking.min_chunk_chars,
        },
        "created_at": pd.Timestamp.now().isoformat(),
    }
    write_json(META_JSON, meta)
    logger.info(f"meta.json guardado: {META_JSON}")

    return store_dir

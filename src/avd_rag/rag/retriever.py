from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np

from avd_rag.config.paths import get_paths
from avd_rag.config.models import EMBED_MODEL
from avd_rag.llm_clients.ollama_client import embed_batch_ollama
from avd_rag.utils.logging import get_logger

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


_STORE_CACHE = None
_EMB_CACHE = None


def reset_store_cache():
    """Limpia la caché del store."""
    global _STORE_CACHE, _EMB_CACHE
    _STORE_CACHE = None
    _EMB_CACHE = None


def _store_dir_for_embed_model(rag_store_root: Path, embed_model: str) -> Path:
    """Genera el directorio del store para un modelo de embeddings."""
    safe = embed_model.replace(":", "_").replace("/", "_").replace("\\", "_").strip()
    return rag_store_root / safe


def load_embeddings_once() -> np.ndarray:
    """Carga embeddings.npy una sola vez y lo deja en caché."""
    global _EMB_CACHE
    if _EMB_CACHE is None:
        paths = get_paths()
        store_dir = _store_dir_for_embed_model(paths.rag_store_root, EMBED_MODEL)
        emb_path = store_dir / "embeddings.npy"
        
        if not emb_path.exists():
            raise FileNotFoundError(f"No existe embeddings.npy: {emb_path}")
        
        _EMB_CACHE = np.load(emb_path)
        if _EMB_CACHE.dtype != np.float32:
            _EMB_CACHE = _EMB_CACHE.astype("float32")
    return _EMB_CACHE


def load_store_once():
    """Carga el store completo (docs, meta, índice) una sola vez."""
    global _STORE_CACHE
    if _STORE_CACHE is None:
        _STORE_CACHE = _load_store()
    return _STORE_CACHE


def _load_store():
    """Cargar docs, meta y backend vectorial."""
    paths = get_paths()
    store_dir = _store_dir_for_embed_model(paths.rag_store_root, EMBED_MODEL)
    
    docs_json = store_dir / "docs.json"
    meta_json = store_dir / "meta.json"
    faiss_path = store_dir / "faiss.index"
    sklearn_pkl = store_dir / "sklearn_nn.pkl"
    
    if not docs_json.exists():
        raise FileNotFoundError(f"No existe docs.json: {docs_json}")
    if not meta_json.exists():
        raise FileNotFoundError(f"No existe meta.json: {meta_json}")
    
    with open(docs_json, "r", encoding="utf-8") as f:
        docs = json.load(f)
    
    with open(meta_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    
    if faiss_path.exists() and HAS_FAISS:
        idx = faiss.read_index(str(faiss_path))
        backend = "faiss"
    elif sklearn_pkl.exists() and HAS_SKLEARN:
        with open(sklearn_pkl, "rb") as f:
            idx = pickle.load(f)
        backend = "sklearn"
    else:
        msg = (
            "No se encontró índice vectorial (FAISS o sklearn). "
            f"Store: {store_dir} | "
            f"faiss.index existe={faiss_path.exists()}, HAS_FAISS={HAS_FAISS} | "
            f"sklearn_nn.pkl existe={sklearn_pkl.exists()}, HAS_SKLEARN={HAS_SKLEARN}. "
        )
        if faiss_path.exists() and not HAS_FAISS:
            msg += "Instala faiss: pip install faiss-cpu"
        elif sklearn_pkl.exists() and not HAS_SKLEARN:
            msg += "Instala scikit-learn: pip install scikit-learn"
        elif not faiss_path.exists() and not sklearn_pkl.exists():
            msg += "Ejecuta preprocesamiento: python scripts/preprocessing/main.py --force-rebuild"
        raise RuntimeError(msg)
    
    return backend, idx, docs, meta


def retrieve(
    query: str,
    k: int = 6,
    embed_model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Recupera los top-k chunks más relevantes para una consulta.
    
    Args:
        query: Texto de la consulta
        k: Número de chunks a recuperar
        embed_model: Modelo de embeddings (usa el config por defecto)
    
    Returns:
        Lista de dicts con: rank, score, title, path, source, chunk_id, text, idx
    """
    embed_model = embed_model or EMBED_MODEL
    
    # Embedding de la consulta
    q_emb = embed_batch_ollama([query], embed_model)[0]
    q = np.asarray(q_emb, dtype="float32")
    q = q / (np.linalg.norm(q) + 1e-12)
    q = q.reshape(1, -1)
    
    # Cargar store
    backend, idx, docs, meta = load_store_once()
    
    if not docs:
        return []
    
    metric = (meta or {}).get("metric", "ip")
    k = int(min(max(k, 1), len(docs)))
    
    # Búsqueda según backend
    if backend == "faiss":
        if hasattr(idx, "hnsw"):
            try:
                idx.hnsw.efSearch = int((meta or {}).get("efSearch", 64))
            except Exception:
                pass
        D, I = idx.search(q.astype("float32"), k)
        D = D[0].tolist()
        I = I[0].tolist()
        if metric == "ip":
            S = [float(max(min(s, 1.0), -1.0)) for s in D]
        else:
            S = [float(max(0.0, min(1.0, 1.0 - 0.5 * d2))) for d2 in D]
    else:
        n_neighbors = min(k, len(docs))
        dist, ind = idx.kneighbors(q, n_neighbors=n_neighbors, return_distance=True)
        I = ind[0].tolist()
        S = [float(1.0 - d) for d in dist[0]]
    
    # Construir resultados
    out = []
    for rank, (i, score) in enumerate(zip(I, S), 1):
        if i is None or i < 0 or i >= len(docs):
            continue
        c = docs[i]
        # Extraer path: usar 'path' si existe, sino 'out_txt', sino 'source'
        path = c.get("path") or c.get("out_txt") or c.get("source") or ""
        # Extraer title: usar 'title' si existe, sino extraer de path/source
        title = c.get("title", "")
        if not title and path:
            try:
                title = Path(path).stem
            except Exception:
                title = ""
        if not title:
            source = c.get("source", "")
            if source:
                try:
                    title = Path(source).stem
                except Exception:
                    title = source
            else:
                title = "Unknown"
        source = c.get("source") or path
        chunk_id = str(c.get("chunk_id", "")) if c.get("chunk_id") is not None else ""
        text_val = str(c.get("text", "")).strip()
        
        out.append({
            "rank": rank,
            "score": float(score),
            "title": title,
            "path": path,
            "source": source,
            "chunk_id": chunk_id,
            "text": text_val,
            "idx": i
        })
    
    return out

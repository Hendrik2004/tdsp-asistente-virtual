# Corpus y Store RAG: rutas alineadas

Este documento describe cómo los scripts de construcción de corpus y el store RAG usan las mismas rutas (`avd_rag.config.paths`).

## Rutas centrales (paths.py)

| Variable           | Ruta típica                            | Uso                                      |
|--------------------|----------------------------------------|------------------------------------------|
| `raw_dir`          | `data/raw`                             | Origen de documentos (PDF, TXT, MD, PY)  |
| `prepared_dir`     | `data/interim/prepared`                | PDFs procesados (.txt, .md)              |
| `text_ready_dir`   | `data/interim/text_ready`              | TXT/PY copiados y convertidos            |
| `index_corpus_csv` | `data/processed/index_corpus.csv`      | Índice leído por `build_store`           |
| `rag_store_root`   | `data/processed/rag_store/<embed_model>/` | Store vectorial (FAISS, docs.json)    |

## Flujo recomendado

### Opción A: Script data_acquisition + build_store

1. Coloca tus documentos en `data/raw`.
2. Ejecuta:
   ```bash
   python scripts/data_acquisition/main.py
   ```
   Escribe en `data/interim/prepared`, `data/interim/text_ready` e `index_corpus.csv`.
3. Construye el store:
   ```bash
   python scripts/preprocessing/main.py --skip-index --force-rebuild
   ```

### Opción B: TDSP preprocessing completo

1. Coloca tus documentos en `data/raw`.
2. Ejecuta:
   ```bash
   python scripts/preprocessing/main.py --force-rebuild
   ```
   Ejecuta `build_index` (escanea `data/raw`) y luego `build_store`.

## Comprobación rápida

```bash
# Ver rutas configuradas
python -c "from avd_rag.config.paths import get_paths; p=get_paths(); print('raw:', p.raw_dir); print('index:', p.index_corpus_csv); print('store:', p.rag_store_root)"
```

Si el store está vacío o las respuestas no usan el contexto esperado, revisa:

1. Que `data/raw` contenga los documentos.
2. Que `index_corpus.csv` exista y tenga rutas `out_txt` que existan.
3. Que el store se haya construido tras el último cambio de corpus (`--force-rebuild`).

**PDFs sin texto útil:** Los PDFs con poco o ningún texto extraíble (p.ej. solo imágenes) se excluyen del índice. Verás `[SKIP] PDF (sin texto útil)` en el log. No contaminan el store RAG.

**Notebooks (.ipynb):** Se convierten automáticamente a .txt y .md (extracción de celdas markdown y código). Se incluyen en el índice si tienen texto útil (≥50 caracteres). Verás `[OK] IPYNB → ...` o `[SKIP] IPYNB (sin texto útil)` en el log.

**Binarios:** Los archivos que parecen binarios (null bytes o >30% caracteres no imprimibles) se excluyen antes de indexar. Verás `Skipping binary file: ...` en el log. Nunca se indexan .pyc, .zip, .png, .db, etc.

**Allowlist de extensiones:** Solo se indexan `.txt`, `.md`, `.pdf`, `.ipynb`, `.html`, `.csv`. Todo lo demás queda fuera.

**Reconstrucción limpia:** Si el índice contenía binarios o datos corruptos, borra el store y reconstruye:
```bash
python scripts/preprocessing/main.py --clean-index --force-rebuild
```

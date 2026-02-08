# Si se ejecuta desde notebook:
# !pip install pymupdf

import os
import shutil
import json
import sys
import contextlib
from pathlib import Path
from datetime import datetime
import warnings

import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module=r"camelot(\.|$)")

# =============================================================================
# CONFIG (TDSP) - Alineado con avd_rag.config.paths para que build_store use este corpus
# =============================================================================
import sys
_src = Path(__file__).resolve().parent.parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from avd_rag.config.paths import get_paths
from avd_rag.ingestion.manifest import make_doc_id

_paths = get_paths()
INPUT_ROOT   = _paths.raw_dir          # data/raw (mismo que index_builder escanea)
PREPARED_DIR = _paths.prepared_dir     # data/interim/prepared
TEXTREADY_DIR= _paths.text_ready_dir   # data/interim/text_ready
INDEX_PATH   = _paths.index_corpus_csv # data/processed/index_corpus.csv

# Excluir carpetas para evitar reprocesar lo generado y basura
EXCLUDE_DIR_NAMES = {
    "processed", "interim",  # evita recursión en salidas TDSP
    ".ipynb_checkpoints", "__pycache__",
    "Corpus_structured", "Corpus Structured",
    "Corpus_txt", "PROCESED REFERENCES", "PROCESSED REFERENCES",
    # Código fuente/paquetes que no son contenido del curso
    "plotly.py", "site-packages", "venv", ".venv", "Lib", "dist-info", "Scripts",
}

# =============================================================================
# util: silenciar stderr (Python y C/Win32)
# =============================================================================
@contextlib.contextmanager
def _suppress_stderr_py_and_native():
    saved_py_stderr, saved_py_stdout = sys.stderr, sys.stdout

    try:
        fd_err = sys.__stderr__.fileno()
    except Exception:
        fd_err = 2
    try:
        fd_out = sys.__stdout__.fileno()
    except Exception:
        fd_out = 1

    saved_fd_err = os.dup(fd_err)
    saved_fd_out = os.dup(fd_out)

    try:
        with open(os.devnull, "w") as devnull:
            sys.stderr = devnull
            sys.stdout = devnull
            os.dup2(devnull.fileno(), fd_err)
            os.dup2(devnull.fileno(), fd_out)
            yield
    finally:
        try:
            os.dup2(saved_fd_err, fd_err)
            os.close(saved_fd_err)
        except Exception:
            pass
        try:
            os.dup2(saved_fd_out, fd_out)
            os.close(saved_fd_out)
        except Exception:
            pass
        sys.stderr = saved_py_stderr
        sys.stdout = saved_py_stdout

# =============================================================================
# backend PDF con fallback
# =============================================================================
try:
    import fitz  # PyMuPDF
    _PDF_BACKEND = "pymupdf"
except Exception:
    fitz = None
    _PDF_BACKEND = "pdfminer"
    from pdfminer.high_level import extract_text as _pdfminer_extract_text

def _extract_with_pymupdf(pdf_path: Path) -> str:
    with _suppress_stderr_py_and_native():
        with fitz.open(str(pdf_path)) as doc:
            return "\n".join(page.get_text("text") for page in doc)

def _extract_with_pdfminer(pdf_path: Path) -> str:
    return _pdfminer_extract_text(str(pdf_path)) or ""

def extract_text_pdf(pdf_path: Path) -> str:
    if fitz is not None:
        try:
            text = _extract_with_pymupdf(pdf_path)
            if len(text.strip()) >= 50:
                return text
            print(f"[WARN] PyMuPDF devolvió poco texto en {pdf_path.name} → usando pdfminer")
        except Exception as e:
            print(f"[WARN] PyMuPDF falló en {pdf_path.name}: {e} → usando pdfminer")
    return _extract_with_pdfminer(pdf_path)

# =============================================================================
# Camelot (opcional)
# =============================================================================
try:
    import camelot
    HAS_CAMELOT = True
except Exception:
    camelot = None
    HAS_CAMELOT = False

def _camelot_read_safely(pdf_path: Path, **kwargs):
    if not HAS_CAMELOT:
        raise RuntimeError("Camelot no está disponible en este entorno.")
    with _suppress_stderr_py_and_native():
        return camelot.read_pdf(str(pdf_path), **kwargs)

# =============================================================================
# Helpers
# =============================================================================
def ensure_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)

def rel_out_under(base_out: Path, rel: Path) -> Path:
    out_dir = base_out / rel.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

def write_json(p: Path, obj: dict):
    ensure_parent(p)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def read_text_safely(path: Path, encodings=("utf-8", "utf-8-sig", "latin-1", "cp1252")) -> str:
    for enc in encodings:
        try:
            return path.read_text(encoding=enc, errors="strict")
        except Exception:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")

def to_markdown_from_text(text: str, title: str) -> str:
    lines = [f"# {title}", ""]
    lines.extend(text.splitlines())
    return "\n".join(lines)

def to_markdown_from_code(code: str, title: str, language: str = "python") -> str:
    return f"# {title}\n\n```{language}\n{code}\n```"

def try_extract_tables(pdf_path: Path, out_dir: Path) -> int:
    if not HAS_CAMELOT:
        # no es error, sólo no está disponible
        return 0

    n_pages = None
    if fitz is not None:
        try:
            with _suppress_stderr_py_and_native():
                with fitz.open(str(pdf_path)) as _d:
                    n_pages = _d.page_count
        except Exception:
            n_pages = None

    def _page_specs(total, step=60):
        if not total:
            yield "all"
            return
        s = 1
        while s <= total:
            e = min(total, s + step - 1)
            yield f"{s}-{e}" if s != e else str(s)
            s = e + 1

    total = 0
    flavors = [
        ("stream",  dict(flavor="stream",  strip_text="\n", edge_tol=50, row_tol=10)),
        ("lattice", dict(flavor="lattice", line_scale=40, copy_text=["h","v"], process_background=True)),
    ]

    for pagespec in _page_specs(n_pages, step=60):
        for flv, kw in flavors:
            try:
                tables = _camelot_read_safely(pdf_path, pages=pagespec, **kw)
                if tables.n == 0:
                    continue
                for i, t in enumerate(tables, start=1):
                    csv_path = out_dir / f"{pdf_path.stem}_table_{total+i:02d}.csv"
                    try:
                        t.to_csv(str(csv_path))
                    except Exception as e_csv:
                        print(f"[WARN] No pude escribir CSV ({flv}, p={pagespec}) en {pdf_path.name}: {e_csv}")
                total += tables.n
            except Exception as e:
                print(f"[WARN] Tablas ({flv}, p={pagespec}) fallaron en {pdf_path.name}: {e}")
                continue

    return total

# =============================================================================
# MAIN
# =============================================================================
def main():
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    TEXTREADY_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    index_rows = []

    for root, dirs, files in os.walk(INPUT_ROOT):
        # Evita entrar a data/processed y otras carpetas excluidas
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIR_NAMES]

        root_path = Path(root)

        for fname in files:
            src = root_path / fname

            # Seguridad: sólo procesar archivos dentro de INPUT_ROOT
            try:
                rel = src.relative_to(INPUT_ROOT)
            except Exception:
                continue

            # --- PDFs ---
            if src.suffix.lower() == ".pdf":
                out_dir = rel_out_under(PREPARED_DIR, rel)

                # Copia PDF para trazabilidad
                dst_pdf = out_dir / src.name
                ensure_parent(dst_pdf)
                try:
                    if not dst_pdf.exists():
                        shutil.copy2(src, dst_pdf)
                except Exception as e:
                    print(f"[WARN] No se pudo copiar PDF {src}: {e}")

                # Extraer texto
                try:
                    with _suppress_stderr_py_and_native():
                        text = extract_text_pdf(src)
                except Exception as e:
                    print(f"[ERROR] Extrayendo texto de {src}: {e}")
                    text = ""

                # Guardar txt/md
                txt_path = out_dir / f"{src.stem}.txt"
                md_path  = out_dir / f"{src.stem}.md"
                try:
                    txt_path.write_text(text, encoding="utf-8")
                    md_path.write_text(to_markdown_from_text(text, src.stem), encoding="utf-8")
                except Exception as e:
                    print(f"[ERROR] Guardando TXT/MD de {src}: {e}")

                # Tablas (si aplica)
                n_tables = try_extract_tables(src, out_dir)

                meta = {
                    "kind": "pdf",
                    "title": src.stem,
                    "source_local": str(src),
                    "out_dir": str(out_dir),
                    "pdf": src.name,
                    "text": txt_path.name,
                    "markdown": md_path.name,
                    "tables_csv_count": n_tables,
                    "processed_at": datetime.now().isoformat(timespec="seconds")
                }
                write_json(out_dir / f"{src.stem}.metadata.json", meta)

                # Solo añadir al índice si hay texto útil (evita contaminar el store RAG)
                MIN_PDF_CHARS = 50
                has_useful_text = (text or "").strip() and len((text or "").strip()) >= MIN_PDF_CHARS

                if has_useful_text:
                    doc_id = make_doc_id(src)
                    index_rows.append({
                        "doc_id": doc_id,
                        "kind": "pdf",
                        "source": str(src),
                        "rel_path": str(rel).replace("\\", "/"),
                        "out_txt": str(txt_path),
                        "out_md": str(md_path),
                        "out_pdf": str(dst_pdf),
                    })
                    print(f"[OK] PDF → {rel}")
                else:
                    print(f"[SKIP] PDF (sin texto útil) → {rel}")

            # --- TXT ---
            elif src.suffix.lower() == ".txt":
                out_dir = rel_out_under(TEXTREADY_DIR, rel)
                dst_txt = out_dir / src.name
                try:
                    shutil.copy2(src, dst_txt)

                    meta = {
                        "kind": "txt_ready",
                        "title": src.stem,
                        "source_local": str(src),
                        "out_path": str(dst_txt),
                        "processed_at": datetime.now().isoformat(timespec="seconds")
                    }
                    write_json(out_dir / f"{src.stem}.metadata.json", meta)

                    doc_id = make_doc_id(src)
                    index_rows.append({
                        "doc_id": doc_id,
                        "kind": "txt_ready",
                        "source": str(src),
                        "rel_path": str(rel).replace("\\", "/"),
                        "out_txt": str(dst_txt),
                        "out_md": "",
                        "out_pdf": "",
                        "tables_csv_count": "",
                    })
                    print(f"[OK] TXT → {rel}")

                except Exception as e:
                    print(f"[WARN] No se pudo copiar TXT {src}: {e}")

            # --- PY ---
            elif src.suffix.lower() == ".py":
                out_dir = rel_out_under(TEXTREADY_DIR, rel)

                dst_py = out_dir / src.name
                ensure_parent(dst_py)
                try:
                    if not dst_py.exists():
                        shutil.copy2(src, dst_py)
                except Exception as e:
                    print(f"[WARN] No se pudo copiar PY {src}: {e}")

                try:
                    code_text = read_text_safely(src)
                except Exception as e:
                    print(f"[ERROR] Leyendo PY {src}: {e}")
                    code_text = ""

                txt_path = out_dir / f"{src.stem}.txt"
                md_path  = out_dir / f"{src.stem}.md"

                try:
                    txt_path.write_text(code_text, encoding="utf-8")
                except Exception as e:
                    print(f"[ERROR] Guardando TXT de {src}: {e}")

                try:
                    md_path.write_text(to_markdown_from_code(code_text, src.stem, "python"), encoding="utf-8")
                except Exception as e:
                    print(f"[ERROR] Guardando MD de {src}: {e}")

                meta = {
                    "kind": "code_py",
                    "title": src.stem,
                    "source_local": str(src),
                    "out_dir": str(out_dir),
                    "py": src.name,
                    "text": txt_path.name,
                    "markdown": md_path.name,
                    "processed_at": datetime.now().isoformat(timespec="seconds")
                }
                write_json(out_dir / f"{src.stem}.metadata.json", meta)

                doc_id = make_doc_id(src)
                index_rows.append({
                    "doc_id": doc_id,
                    "kind": "code_py",
                    "source": str(src),
                    "rel_path": str(rel).replace("\\", "/"),
                    "out_txt": str(txt_path),
                    "out_md": str(md_path),
                    "out_pdf": "",
                    "tables_csv_count": ""
                })
                print(f"[OK] PY → {rel}")

            else:
                continue

    # Guardar índice global (formato compatible con avd_rag store_builder)
    try:
        cols = ["doc_id", "kind", "source", "rel_path", "out_txt", "out_md", "out_pdf"]
        df = pd.DataFrame(index_rows, columns=cols)
        df.to_csv(INDEX_PATH, index=False, encoding="utf-8-sig")
        print(f"\n[INDEX] {INDEX_PATH}")
        print(f"[INFO] Prepared: {PREPARED_DIR}")
        print(f"[INFO] TextReady: {TEXTREADY_DIR}")
        print(f"[INFO] Ejecuta build_store para generar el store RAG: python scripts/preprocessing/main.py --skip-index --force-rebuild")
    except Exception as e:
        print(f"[WARN] No se pudo escribir índice global: {e}")

if __name__ == "__main__":
    main()

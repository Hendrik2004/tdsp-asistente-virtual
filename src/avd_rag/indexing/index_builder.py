from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd

from avd_rag.config.paths import get_paths
from avd_rag.utils.logging import get_logger
from avd_rag.utils.io import ensure_dir, write_json, safe_write_text, read_text_safely, is_probably_binary
from avd_rag.ingestion.scanner import scan_documents
from avd_rag.ingestion.converters import to_markdown_from_text, to_markdown_from_code
from avd_rag.ingestion.extractors_pdf import extract_text_from_pdf
from avd_rag.ingestion.extractors_ipynb import extract_text_from_ipynb
from avd_rag.ingestion.manifest import (
    load_manifest,
    save_manifest,
    ManifestEntry,
    make_doc_id,
)

logger = get_logger(__name__)


@dataclass
class IndexBuilderConfig:
    # Allowlist: solo extensiones con contenido textual útil para RAG
    # HTML/CSV excluidos por defecto (muchos son assets web, no contenido educativo)
    include_exts: Tuple[str, ...] = (".txt", ".md", ".pdf", ".ipynb")
    exclude_dir_names: Tuple[str, ...] = (
        ".ipynb_checkpoints",
        "__pycache__",
        "Corpus_structured",
        "Corpus Structured",
        "Corpus_txt",
        "PROCESED REFERENCES",
        "PROCESSED REFERENCES",
        # Excluir código fuente/paquetes que no son contenido del curso
        "plotly.py",
        "site-packages",
        "venv",
        ".venv",
        "Lib",
        "dist-info",
        "Scripts",
    )
    # Archivos que no deben indexarse (metadatos, no contenido RAG)
    exclude_file_names: Tuple[str, ...] = ("index_corpus.csv", "manifest.jsonl")
    overwrite_outputs: bool = False
    min_text_chars_pdf: int = 50
    write_markdown: bool = True


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _infer_kind(path: Path) -> str:
    suf = path.suffix.lower()
    if suf == ".pdf":
        return "pdf"
    if suf == ".txt":
        return "txt"
    if suf == ".md":
        return "md"
    if suf == ".ipynb":
        return "ipynb"
    if suf == ".html":
        return "html"
    if suf == ".csv":
        return "csv"
    return "other"


def _html_to_text(html: str) -> str:
    """Extrae texto plano de HTML (strip tags). Usa solo stdlib."""
    import re
    text = re.sub(r"<script[^>]*>[\s\S]*?</script>", " ", html, flags=re.IGNORECASE)
    text = re.sub(r"<style[^>]*>[\s\S]*?</style>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _rel_to(root: Path, p: Path) -> Path:
    try:
        return p.relative_to(root)
    except Exception:
        return Path(p.name)


def build_index(cfg: Optional[IndexBuilderConfig] = None) -> Path:
    cfg = cfg or IndexBuilderConfig()
    paths = get_paths()

    raw_root: Path = paths.raw_dir
    processed_root: Path = paths.processed_dir
    prepared_dir: Path = paths.prepared_dir
    text_ready_dir: Path = paths.text_ready_dir
    index_csv: Path = paths.index_corpus_csv
    manifest_path: Path = paths.manifest_path

    ensure_dir(processed_root)
    ensure_dir(prepared_dir)
    ensure_dir(text_ready_dir)

    logger.info(f"RAW_ROOT: {raw_root}")
    logger.info(f"PROCESSED_ROOT: {processed_root}")
    logger.info(f"PREPARED_DIR: {prepared_dir}")
    logger.info(f"TEXTREADY_DIR: {text_ready_dir}")
    logger.info(f"INDEX_CSV: {index_csv}")
    logger.info(f"MANIFEST: {manifest_path}")

    manifest = load_manifest(manifest_path)

    docs = scan_documents(
        root=raw_root,
        exclude_dir_names=set(cfg.exclude_dir_names),
        include_exts=set(cfg.include_exts),
    )
    logger.info(f"Documentos detectados: {len(docs)}")

    index_rows: List[Dict[str, Any]] = []

    for src in docs:
        src = Path(src)
        if src.name in cfg.exclude_file_names:
            logger.debug(f"[SKIP] Archivo meta excluido: {src.name}")
            continue
        kind = _infer_kind(src)
        rel = _rel_to(raw_root, src)
        doc_id = make_doc_id(src)

        entry: ManifestEntry = manifest.get(doc_id) or ManifestEntry(
            doc_id=doc_id,
            kind=kind,
            source=str(src),
            rel_path=str(rel).replace("\\", "/"),
            status="pending",
            created_at=_now_iso(),
            updated_at=_now_iso(),
            outputs={},
            meta={},
        )

        try:
            if kind == "pdf":
                out_dir = prepared_dir / rel.parent
                ensure_dir(out_dir)

                dst_pdf = out_dir / src.name
                if cfg.overwrite_outputs or (not dst_pdf.exists()):
                    dst_pdf.write_bytes(src.read_bytes())

                text = extract_text_from_pdf(src)
                text_stripped = (text or "").strip()
                has_useful_text = text_stripped and len(text_stripped) >= cfg.min_text_chars_pdf

                if not has_useful_text:
                    logger.warning(f"PDF con poco texto extraíble (excluido del índice): {src}")

                txt_path = out_dir / f"{src.stem}.txt"
                md_path = out_dir / f"{src.stem}.md"

                if cfg.overwrite_outputs or (not txt_path.exists()):
                    safe_write_text(txt_path, text or "", encoding="utf-8")

                if cfg.write_markdown:
                    md = to_markdown_from_text(text or "", title=src.stem)
                    if cfg.overwrite_outputs or (not md_path.exists()):
                        safe_write_text(md_path, md, encoding="utf-8")

                meta = {
                    "kind": "pdf",
                    "title": src.stem,
                    "source_local": str(src),
                    "rel_path": str(rel).replace("\\", "/"),
                    "out_dir": str(out_dir),
                    "pdf": src.name,
                    "text": txt_path.name,
                    "markdown": md_path.name if cfg.write_markdown else "",
                    "processed_at": _now_iso(),
                }
                write_json(out_dir / f"{src.stem}.metadata.json", meta)

                entry.status = "ok" if has_useful_text else "skipped_low_text"
                entry.updated_at = _now_iso()
                entry.outputs = {
                    "out_pdf": str(dst_pdf),
                    "out_txt": str(txt_path),
                    "out_md": str(md_path) if cfg.write_markdown else "",
                    "metadata": str(out_dir / f"{src.stem}.metadata.json"),
                }
                entry.meta = meta

                # Solo añadir al índice si el PDF tiene texto útil para el RAG
                if has_useful_text:
                    index_rows.append({
                        "doc_id": doc_id,
                        "kind": "pdf",
                        "source": str(src),
                        "rel_path": str(rel).replace("\\", "/"),
                        "out_txt": str(txt_path),
                        "out_md": str(md_path) if cfg.write_markdown else "",
                        "out_pdf": str(dst_pdf),
                    })
                    logger.info(f"[OK] PDF → {rel}")
                else:
                    logger.info(f"[SKIP] PDF (sin texto útil) → {rel}")

            elif kind in {"txt", "md", "html", "csv"}:
                # Binarios → skip (nunca indexar binarios como texto)
                try:
                    raw_bytes = src.read_bytes()
                    if is_probably_binary(raw_bytes):
                        logger.warning(f"Skipping binary file: {src}")
                        entry.status = "skipped_binary"
                        entry.updated_at = _now_iso()
                        manifest[doc_id] = entry
                        continue
                except Exception as e:
                    logger.warning(f"Error leyendo {src}: {e}")
                    entry.status = "error"
                    entry.updated_at = _now_iso()
                    entry.meta = {"error": str(e)}
                    manifest[doc_id] = entry
                    continue

                out_dir = text_ready_dir / rel.parent
                ensure_dir(out_dir)

                dst_orig = out_dir / src.name
                if cfg.overwrite_outputs or (not dst_orig.exists()):
                    dst_orig.write_bytes(raw_bytes)

                if kind == "txt":
                    txt_path = dst_orig
                    md_path = out_dir / f"{src.stem}.md"
                    if cfg.write_markdown and (cfg.overwrite_outputs or (not md_path.exists())):
                        text = raw_bytes.decode("utf-8", errors="replace")
                        md = to_markdown_from_text(text or "", title=src.stem)
                        safe_write_text(md_path, md, encoding="utf-8")

                elif kind == "md":
                    txt_path = out_dir / f"{src.stem}.txt"
                    if cfg.overwrite_outputs or (not txt_path.exists()):
                        md_text = raw_bytes.decode("utf-8", errors="replace")
                        safe_write_text(txt_path, md_text or "", encoding="utf-8")
                    md_path = dst_orig

                elif kind == "html":
                    txt_path = out_dir / f"{src.stem}.txt"
                    if cfg.overwrite_outputs or (not txt_path.exists()):
                        html_text = raw_bytes.decode("utf-8", errors="replace")
                        plain = _html_to_text(html_text)
                        safe_write_text(txt_path, plain, encoding="utf-8")
                    md_path = out_dir / f"{src.stem}.md"
                    if cfg.write_markdown and (cfg.overwrite_outputs or (not md_path.exists())):
                        html_text = raw_bytes.decode("utf-8", errors="replace")
                        plain = _html_to_text(html_text)
                        md = to_markdown_from_text(plain or "", title=src.stem)
                        safe_write_text(md_path, md, encoding="utf-8")

                else:  # csv
                    txt_path = out_dir / f"{src.stem}.txt"
                    if cfg.overwrite_outputs or (not txt_path.exists()):
                        csv_text = raw_bytes.decode("utf-8", errors="replace")
                        safe_write_text(txt_path, csv_text or "", encoding="utf-8")
                    md_path = out_dir / f"{src.stem}.md"
                    if cfg.write_markdown and (cfg.overwrite_outputs or (not md_path.exists())):
                        csv_text = raw_bytes.decode("utf-8", errors="replace")
                        md = to_markdown_from_text(csv_text or "", title=src.stem)
                        safe_write_text(md_path, md, encoding="utf-8")

                meta = {
                    "kind": kind,
                    "title": src.stem,
                    "source_local": str(src),
                    "rel_path": str(rel).replace("\\", "/"),
                    "out_dir": str(out_dir),
                    "original": dst_orig.name,
                    "out_txt": txt_path.name,
                    "out_md": md_path.name if cfg.write_markdown else "",
                    "processed_at": _now_iso(),
                }
                write_json(out_dir / f"{src.stem}.metadata.json", meta)

                entry.status = "ok"
                entry.updated_at = _now_iso()
                entry.outputs = {
                    "out_original": str(dst_orig),
                    "out_txt": str(txt_path),
                    "out_md": str(md_path) if cfg.write_markdown else "",
                    "metadata": str(out_dir / f"{src.stem}.metadata.json"),
                }
                entry.meta = meta

                index_rows.append({
                    "doc_id": doc_id,
                    "kind": kind,
                    "source": str(src),
                    "rel_path": str(rel).replace("\\", "/"),
                    "out_txt": str(txt_path),
                    "out_md": str(md_path) if cfg.write_markdown else "",
                    "out_pdf": "",
                })

                logger.info(f"[OK] {kind.upper()} → {rel}")

            elif kind == "ipynb":
                out_dir = text_ready_dir / rel.parent
                ensure_dir(out_dir)

                dst = out_dir / src.name
                if cfg.overwrite_outputs or (not dst.exists()):
                    dst.write_bytes(src.read_bytes())

                text = extract_text_from_ipynb(src)
                txt_path = out_dir / f"{src.stem}.txt"
                md_path = out_dir / f"{src.stem}.md"
                if cfg.overwrite_outputs or (not txt_path.exists()):
                    safe_write_text(txt_path, text or "", encoding="utf-8")
                if cfg.write_markdown and (cfg.overwrite_outputs or (not md_path.exists())):
                    md = to_markdown_from_text(text or "", title=src.stem)
                    safe_write_text(md_path, md, encoding="utf-8")

                has_useful_text = (text or "").strip() and len((text or "").strip()) >= cfg.min_text_chars_pdf
                if not has_useful_text:
                    logger.warning(f"Notebook con poco texto (excluido del índice): {src}")

                meta = {
                    "kind": "ipynb",
                    "title": src.stem,
                    "source_local": str(src),
                    "rel_path": str(rel).replace("\\", "/"),
                    "out_dir": str(out_dir),
                    "out_path": str(dst),
                    "out_txt": txt_path.name,
                    "out_md": md_path.name if cfg.write_markdown else "",
                    "processed_at": _now_iso(),
                }
                write_json(out_dir / f"{src.stem}.metadata.json", meta)

                entry.status = "ok" if has_useful_text else "skipped_low_text"
                entry.updated_at = _now_iso()
                entry.outputs = {
                    "out_path": str(dst),
                    "out_txt": str(txt_path),
                    "out_md": str(md_path) if cfg.write_markdown else "",
                    "metadata": str(out_dir / f"{src.stem}.metadata.json"),
                }
                entry.meta = meta

                if has_useful_text:
                    index_rows.append({
                        "doc_id": doc_id,
                        "kind": "ipynb",
                        "source": str(src),
                        "rel_path": str(rel).replace("\\", "/"),
                        "out_txt": str(txt_path),
                        "out_md": str(md_path) if cfg.write_markdown else "",
                        "out_pdf": "",
                    })
                    logger.info(f"[OK] IPYNB → {rel}")
                else:
                    logger.info(f"[SKIP] IPYNB (sin texto útil) → {rel}")

            else:
                logger.info(f"[SKIP] Extensión no manejada: {src}")
                entry.status = "pending"
                entry.updated_at = _now_iso()

        except Exception as e:
            logger.exception(f"[ERROR] Procesando {src}: {e}")
            entry.status = "error"
            entry.updated_at = _now_iso()
            entry.meta = {"error": str(e)}

        manifest[doc_id] = entry

    df = pd.DataFrame(
        index_rows,
        columns=["doc_id", "kind", "source", "rel_path", "out_txt", "out_md", "out_pdf"],
    )
    ensure_dir(index_csv.parent)
    df.to_csv(index_csv, index=False, encoding="utf-8-sig")

    save_manifest(manifest_path, manifest)

    logger.info(f"Index guardado: {index_csv}")
    logger.info(f"Manifest guardado: {manifest_path}")
    logger.info(f"Filas index: {len(df)}")

    return index_csv

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_manifest_line(manifest_path: Path, record: Dict[str, Any]) -> None:
    ensure_parent(manifest_path)
    line = json.dumps(record, ensure_ascii=False)
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def base_record(
    source_path: Path,
    rel_path: Path,
    kind: str,
    week: Optional[str],
    **extra: Any
) -> Dict[str, Any]:
    rec = {
        "source_path": str(source_path),
        "rel_path": str(rel_path).replace("\\", "/"),
        "kind": kind,
        "week": week or "",
        "processed_at": _now_iso(),
    }
    rec.update(extra)
    return rec


def make_doc_id(source_path: Path) -> str:
    """
    ID estable basado en ruta absoluta + mtime + size.
    Si quieres máxima estabilidad aunque cambie mtime, usa solo ruta.
    """
    p = Path(source_path)
    try:
        stat = p.stat()
        payload = f"{p.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"
    except Exception:
        payload = str(p.resolve())
    return hashlib.sha1(payload.encode("utf-8", errors="ignore")).hexdigest()


@dataclass
class ManifestEntry:
    doc_id: str
    kind: str
    source: str
    rel_path: str
    status: str  # pending|ok|error
    created_at: str
    updated_at: str
    outputs: Dict[str, Any]
    meta: Dict[str, Any]


ManifestState = Dict[str, ManifestEntry]


def load_manifest(manifest_path: Path) -> ManifestState:
    """
    Lee manifest.jsonl y reconstruye el último estado por doc_id.
    """
    state: ManifestState = {}
    if not Path(manifest_path).exists():
        return state

    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue

            doc_id = (rec.get("doc_id") or "").strip()
            if not doc_id:
                continue

            # Normalizamos a ManifestEntry
            prev = state.get(doc_id)
            created_at = rec.get("created_at") or (prev.created_at if prev else _now_iso())
            entry = ManifestEntry(
                doc_id=doc_id,
                kind=rec.get("kind", prev.kind if prev else ""),
                source=rec.get("source", prev.source if prev else ""),
                rel_path=rec.get("rel_path", prev.rel_path if prev else ""),
                status=rec.get("status", prev.status if prev else "pending"),
                created_at=created_at,
                updated_at=rec.get("updated_at") or rec.get("processed_at") or _now_iso(),
                outputs=rec.get("outputs") or (prev.outputs if prev else {}),
                meta=rec.get("meta") or (prev.meta if prev else {}),
            )
            state[doc_id] = entry

    return state


def save_manifest(manifest_path: Path, state: ManifestState) -> None:
    """
    Persistencia: re-escribe un snapshot completo como JSONL (una línea por doc_id).
    Esto facilita lectura rápida y mantiene auditabilidad si quieres versionarlo.
    """
    ensure_parent(manifest_path)
    tmp = manifest_path.with_suffix(".jsonl.tmp")

    with open(tmp, "w", encoding="utf-8") as f:
        for doc_id, entry in state.items():
            rec = asdict(entry)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    tmp.replace(manifest_path)

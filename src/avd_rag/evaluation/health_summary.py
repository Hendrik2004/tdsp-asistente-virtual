"""
Resumen operativo de salud del pipeline de evaluación (DAMR + RAGAS).

Proporciona tasas consistentes para GUI/reporte: parseable vs válido, ejecución vs resultado útil.
Incluye normalización (clamp, redondeo), semáforos (OK/WARN/CRIT) y trazabilidad (run_id, timestamp).

Uso:
    from avd_rag.evaluation.health_summary import get_evaluation_health_summary
    summary = get_evaluation_health_summary(run_id="eval-2024-01-24")
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, Optional

_RATE_DECIMALS = 4  # decimales para UI


def _clamp_rate(val: float) -> float:
    """Clamp a [0, 1] y redondea. NaN/Inf → 0."""
    if val != val or not math.isfinite(val):  # NaN o Inf
        return 0.0
    return round(max(0.0, min(1.0, val)), _RATE_DECIMALS)


# Budget metas para regresión automática (CI); comparar actual vs budget
BUDGET_INVALID_RATE = 0.05
BUDGET_AVAILABILITY_RATE = 0.85
BUDGET_EMPTY_RATE = 0.10


def _compute_damr_status(
    invalid_rate: float,
    repair_rate_total: float,
    json_error_rate: float,
) -> tuple[str, list[str]]:
    """
    Semáforo DAMR para UI. Orden determinista: no_data (externo) → crit → ok → warn.
    Retorna (status, status_reasons).
    """
    reasons: list[str] = []
    if invalid_rate > 0.05:
        reasons.append("invalid_rate_high")
    if json_error_rate > 0.02:
        reasons.append("json_error_rate_high")
    if repair_rate_total > 0.10:
        reasons.append("repair_rate_high")

    # Orden: crit → ok → warn (no_data se maneja aparte cuando total==0)
    if invalid_rate > 0.05 or json_error_rate > 0.02:
        return ("crit", reasons or ["threshold_exceeded"])
    if invalid_rate <= 0.02 and repair_rate_total <= 0.10:
        return ("ok", [])
    if invalid_rate <= 0.05 or repair_rate_total <= 0.25:
        return ("warn", reasons or ["near_threshold"])
    return ("warn", reasons or ["fallback"])


def _compute_ragas_status(
    availability_rate: float,
    degradation_rate: float,
    empty_rate: float,
    total: int,
) -> tuple[str, list[str]]:
    """
    Semáforo RAGAS para UI. Orden determinista: no_data → crit → ok → warn.
    Retorna (status, status_reasons).
    """
    if total == 0:
        return ("no_data", [])

    reasons: list[str] = []
    if availability_rate < 0.85:
        reasons.append("availability_low")
    if empty_rate > 0.10:
        reasons.append("empty_rate_high")
    if degradation_rate > 0:
        reasons.append("models_degraded")

    # Orden: crit → ok → warn
    if availability_rate < 0.85 or empty_rate > 0.10:
        return ("crit", reasons or ["threshold_exceeded"])
    if availability_rate >= 0.95 and degradation_rate == 0:
        return ("ok", [])
    if availability_rate >= 0.85 or degradation_rate <= 0.25:
        return ("warn", reasons or ["near_threshold"])
    return ("warn", reasons or ["fallback"])


def get_evaluation_health_summary(
    run_id: Optional[str] = None,
    version: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retorna resumen operativo para GUI/reporte final.

    Incluye:
    - meta: generated_at (ISO), run_id, version (opcional)
    - damr/ragas: tasas normalizadas (clamp [0,1], 4 decimales), status (ok|warn|crit|no_data)

    Args:
        run_id: ID de corrida (opcional).
        version: Git commit corto o string manual (opcional).
    """
    from avd_rag.evaluation.llm_judge import get_damr_json_health
    from avd_rag.evaluation.ragas_metrics import (
        get_ragas_json_health,
        get_ragas_degraded_models,
    )

    damr_raw = get_damr_json_health()
    ragas_raw = get_ragas_json_health()
    degraded = get_ragas_degraded_models()

    # DAMR
    total_damr = damr_raw["parse_ok"] + damr_raw["invalid_structure"] + damr_raw["invalid_json"]
    if total_damr == 0:
        valid_rate = invalid_rate = repair_rate_total = repair_share_of_parsed = 0.0
        structure_error_rate = json_error_rate = 0.0
        damr_status, damr_reasons = "no_data", []
    else:
        valid_rate = _clamp_rate(damr_raw["parse_ok"] / total_damr)
        invalid_rate = _clamp_rate((damr_raw["invalid_structure"] + damr_raw["invalid_json"]) / total_damr)
        repair_rate_total = _clamp_rate(damr_raw["repaired_ok"] / total_damr)
        repair_share_of_parsed = _clamp_rate(damr_raw["repaired_ok"] / max(1, damr_raw["parse_ok"]))
        structure_error_rate = _clamp_rate(damr_raw["invalid_structure"] / total_damr)
        json_error_rate = _clamp_rate(damr_raw["invalid_json"] / total_damr)
        damr_status, damr_reasons = _compute_damr_status(invalid_rate, repair_rate_total, json_error_rate)

    # RAGAS
    total_ragas = ragas_raw["success"] + ragas_raw["failure"] + ragas_raw["empty_result"]
    total_calls = ragas_raw.get("total_calls", total_ragas)
    models_seen = ragas_raw.get("models_seen", [])
    num_models_seen = len(models_seen)
    num_degraded = len(degraded)
    degradation_rate = _clamp_rate(num_degraded / max(1, num_models_seen))

    if total_ragas == 0:
        availability_rate = failure_rate = empty_rate = 0.0
        ragas_status, ragas_reasons = "no_data", []
    else:
        availability_rate = _clamp_rate(ragas_raw["success"] / total_ragas)
        failure_rate = _clamp_rate(ragas_raw["failure"] / total_ragas)
        empty_rate = _clamp_rate(ragas_raw["empty_result"] / total_ragas)
        ragas_status, ragas_reasons = _compute_ragas_status(
            availability_rate, degradation_rate, empty_rate, total_ragas
        )

    meta: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if run_id is not None:
        meta["run_id"] = str(run_id)
    if version is not None:
        meta["version"] = str(version)

    # Last error sample (tipo, clase, modelos; sin snippets por tamaño)
    damr_last = {
        "last_error_type": damr_raw.get("last_error_type", "") or "",
        "last_error_class": damr_raw.get("last_error_class", "") or "",
    }
    ragas_last = {
        "last_error_type": ragas_raw.get("last_error_type", "") or "",
        "last_error_class": ragas_raw.get("last_error_class", "") or "",
        "last_failed_models": ragas_raw.get("last_failed_models", []) or [],
    }
    top_offenders = ragas_raw.get("top_offenders", {})

    return {
        "meta": meta,
        "damr": {
            "total": total_damr,
            "valid_rate": valid_rate,
            "invalid_rate": invalid_rate,
            "repair_rate_total": repair_rate_total,
            "repair_share_of_parsed": repair_share_of_parsed,
            "structure_error_rate": structure_error_rate,
            "json_error_rate": json_error_rate,
            "status": damr_status,
            "status_reasons": damr_reasons,
            "budget_invalid_rate": BUDGET_INVALID_RATE,
            "last_error_type": damr_last["last_error_type"],
            "last_error_class": damr_last["last_error_class"],
        },
        "ragas": {
            "total": total_ragas,
            "total_calls": total_calls,
            "availability_rate": availability_rate,
            "failure_rate": failure_rate,
            "empty_rate": empty_rate,
            "models_seen": models_seen,
            "num_models_seen": num_models_seen,
            "degraded_models": degraded,
            "num_degraded": num_degraded,
            "degradation_rate": degradation_rate,
            "status": ragas_status,
            "status_reasons": ragas_reasons,
            "budget_availability_rate": BUDGET_AVAILABILITY_RATE,
            "budget_empty_rate": BUDGET_EMPTY_RATE,
            "last_error_type": ragas_last["last_error_type"],
            "last_error_class": ragas_last["last_error_class"],
            "last_failed_models": ragas_last["last_failed_models"],
            "top_offenders": top_offenders,
        },
    }

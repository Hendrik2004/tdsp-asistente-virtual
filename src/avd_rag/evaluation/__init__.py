from __future__ import annotations

from avd_rag.evaluation.ragas_metrics import (
    compute_ragas_metrics_for_pipeline,
    build_ragas_llm_ollama,
    build_ragas_embeddings_ollama,
    select_metrics,
    HAS_RAGAS,
    RAGAS_METRIC_KEYS,
    get_ragas_json_health,
    get_ragas_degraded_models,
)
from avd_rag.evaluation.llm_judge import (
    ask_judge,
    build_judge_prompt,
    context_to_str,
    is_no_context_answer,
    _desired_for_profile,
    AI_TUTOR_DIMENSIONS,
    AI_TUTOR_DESIRED_TUTOR,
    AI_TUTOR_DESIRED_QA,
    AI_TUTOR_DESIRED_QA_STRICT,
    get_damr_json_health,
)
from avd_rag.evaluation.health_summary import get_evaluation_health_summary

__all__ = [
    "compute_ragas_metrics_for_pipeline",
    "build_ragas_llm_ollama",
    "build_ragas_embeddings_ollama",
    "select_metrics",
    "HAS_RAGAS",
    "RAGAS_METRIC_KEYS",
    "ask_judge",
    "build_judge_prompt",
    "context_to_str",
    "is_no_context_answer",
    "_desired_for_profile",
    "AI_TUTOR_DIMENSIONS",
    "AI_TUTOR_DESIRED_TUTOR",
    "AI_TUTOR_DESIRED_QA",
    "AI_TUTOR_DESIRED_QA_STRICT",
    "get_evaluation_health_summary",
    "get_ragas_json_health",
    "get_ragas_degraded_models",
    "get_damr_json_health",
]

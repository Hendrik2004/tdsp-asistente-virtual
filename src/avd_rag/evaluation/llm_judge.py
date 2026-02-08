from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from avd_rag.llm_clients.ollama_client import chat_ollama, DAMR_JUDGE_SCHEMA
from avd_rag.llm_clients.openai_client import chat_openai
from avd_rag.config.models import JUDGE_MODEL_DEFAULT, RUNTIME
from avd_rag.utils.logging import get_logger

logger = get_logger(__name__)

# Contrato del juez: JSON entre marcadores; retries para parseo fallido
JUDGE_MAX_RETRIES = 3
JUDGE_MAX_TOKENS = 4096  # Evita truncado en modo tutor con rationale largo
JUDGE_TEMPERATURE = 0.0
RATIONALE_MAX_CHARS = 300


def extract_json_block(text: str) -> Optional[str]:
    """
    Extrae el bloque JSON de la salida del juez.
    1) Si existe BEGIN_JSON ... END_JSON → toma eso.
    2) Si no, busca el primer { y el último } (heurística).
    3) Si no hay {} → devuelve None.
    """
    if not (text or "").strip():
        return None
    text = text.strip()
    # 1) Marcadores
    m = re.search(r"BEGIN_JSON\s*(\{.*\})\s*END_JSON", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip()
    # 2) Heurística: primer { ... último }
    i = text.find("{")
    j = text.rfind("}")
    if i != -1 and j != -1 and j > i:
        return text[i : j + 1].strip()
    return None


def _extract_first_complete_json(text: str) -> Optional[str]:
    """
    Repair layer: extrae el primer {...} balanceado (para JSON truncado).
    Ignora llaves dentro de strings: trackea in_string, escape y solo cuenta { } fuera de strings.
    """
    if not text or "{" not in text:
        return None
    start = text.find("{")
    depth = 0
    in_str = False
    escape = False
    quote: Optional[str] = None
    i = start
    while i < len(text):
        c = text[i]
        if in_str:
            if escape:
                escape = False
                i += 1
                continue
            if c == "\\":
                escape = True
                i += 1
                continue
            if c == quote:
                in_str = False
            i += 1
            continue
        if c in ('"', "'"):
            in_str = True
            quote = c
            i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    return None


def safe_parse_json(text: str, used_repair: Optional[list] = None) -> Optional[Dict[str, Any]]:
    """
    Parsea JSON tras extraer bloque. Si falla, intenta repair layer (primer {...} balanceado).
    used_repair: si se pasa lista, append True si se usó repair.
    """
    block = extract_json_block(text)
    repaired = False
    if not block:
        block = _extract_first_complete_json(text)
        repaired = block is not None
    if not block:
        return None
    try:
        out = json.loads(block)
        if used_repair is not None and repaired:
            used_repair.append(True)
        return out
    except json.JSONDecodeError:
        if not repaired:
            block2 = _extract_first_complete_json(text)
            if block2:
                try:
                    out = json.loads(block2)
                    if used_repair is not None:
                        used_repair.append(True)
                    return out
                except json.JSONDecodeError:
                    pass
        return None


_RE_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _safe_snippet(raw: str, head: int = 200, tail: int = 200) -> str:
    """
    Snippet seguro para debug: primeros + últimos N chars.
    Sanitiza: colapsa whitespace, elimina caracteres de control, corta líneas muy largas.
    Solo para logs DEBUG; evita filtrar accidentalmente contexto sensible.
    """
    if not raw:
        return ""
    s = (raw or "").strip()
    s = _RE_CONTROL.sub("", s)
    s = re.sub(r"\s+", " ", s)
    lines = s.split("\n")
    clipped = []
    for ln in lines:
        clipped.append(ln[:120] + "…" if len(ln) > 120 else ln)
    s = "\n".join(clipped)
    if len(s) <= head + tail:
        return s[:500]
    return f"{s[:head]} ... [truncado] ... {s[-tail:]}"


# Métricas JSON health (para monitoreo operativo)
_damr_health = {"parse_ok": 0, "repaired_ok": 0, "invalid_structure": 0, "invalid_json": 0}
_damr_health_lock = threading.Lock()
_damr_last_error: Dict[str, str] = {"type": "", "class": ""}


def _update_damr_last_error(judge_error: str) -> None:
    """Actualiza último error para health summary (diagnóstico rápido)."""
    with _damr_health_lock:
        _damr_last_error["type"] = judge_error or ""
        _damr_last_error["class"] = "InvalidStructure" if judge_error == "invalid_structure" else "InvalidJSON"


def get_damr_json_health() -> Dict[str, Any]:
    """Retorna contadores: parse_ok, repaired_ok, invalid_structure, invalid_json, last_error_type, last_error_class."""
    with _damr_health_lock:
        h = dict(_damr_health)
        h["last_error_type"] = _damr_last_error.get("type", "")
        h["last_error_class"] = _damr_last_error.get("class", "")
        return h


def _validate_damr_structure(data: Any) -> bool:
    """True si data tiene estructura válida: per_model lista no vacía con model y labels."""
    if not isinstance(data, dict):
        return False
    pm = data.get("per_model")
    if not isinstance(pm, list) or len(pm) == 0:
        return False
    for item in pm:
        if not isinstance(item, dict):
            return False
        if "labels" not in item or not isinstance(item.get("labels"), dict):
            return False
    return True

# DAMR: el juez evalúa 9 dimensiones, pero el SCORE depende del perfil.
# - Groundedness excluido del score: RAGAS Faithfulness ya lo mide.
# - Tutor: 6 dimensiones (excluye mistake_*, groundedness) → score X/6.
# - QA / qa_strict: 4 dimensiones (excluye groundedness) → score X/4.

AI_TUTOR_DIMENSIONS = [
    "groundedness", "mistake_identification", "mistake_location", "revealing_answer",
    "providing_guidance", "actionability", "coherence", "tutor_tone", "human_likeness",
]

AI_TUTOR_LABELS = {
    "groundedness": ["Supported", "Partially_supported", "Unsupported"],
    "mistake_identification": ["Yes", "To some extent", "No"],
    "mistake_location": ["Yes", "To some extent", "No"],
    "revealing_answer": ["Yes_correct", "Yes_incorrect", "No"],
    "providing_guidance": ["Yes", "To some extent", "No"],
    "actionability": ["Yes", "To some extent", "No"],
    "coherence": ["Yes", "To some extent", "No"],
    "tutor_tone": ["Encouraging", "Neutral", "Offensive"],
    "human_likeness": ["Yes", "To some extent", "No"],
}

AI_TUTOR_DESIRED_TUTOR = {
    "groundedness": "Supported",
    "mistake_identification": "No",  # N/A para preguntas conceptuales (no hay trabajo que revisar)
    "mistake_location": "No",  # N/A para preguntas conceptuales
    "revealing_answer": "No",
    "providing_guidance": "Yes",
    "actionability": "Yes",
    "coherence": "Yes",
    "tutor_tone": "Encouraging",
    "human_likeness": "Yes",
}

AI_TUTOR_DESIRED_QA = {
    "groundedness": "Supported",
    "mistake_identification": "No",  # No debe buscar errores, solo responder
    "mistake_location": "No",  # No debe localizar errores
    "revealing_answer": "Yes_correct",  # DEBE dar respuesta directa y correcta
    "providing_guidance": "No",  # NO debe dar pistas pedagógicas extensas (QA directo)
    "actionability": "No",  # NO debe sugerir acciones obligatoriamente (QA puede ser informativo)
    "coherence": "Yes",  # Debe ser coherente
    "tutor_tone": "Neutral",  # Tono profesional, no necesariamente alentador (QA directo)
    "human_likeness": "Yes",  # Debe sonar natural y humano
}

AI_TUTOR_DESIRED_QA_STRICT = {
    "groundedness": "Supported",
    "mistake_identification": "No",  # No debe buscar errores, solo responder
    "mistake_location": "No",  # No debe localizar errores
    "revealing_answer": "Yes_correct",  # DEBE dar respuesta directa y correcta
    "providing_guidance": "No",  # NO debe dar pistas pedagógicas
    "actionability": "No",  # NO debe sugerir acciones, solo responder
    "coherence": "Yes",  # Debe ser coherente
    "tutor_tone": "Neutral",  # Tono profesional, no pedagógico
    "human_likeness": "To some extent",  # Puede ser un poco robótico, pero claro
}


def _desired_for_profile(profile: str) -> Dict[str, Optional[str]]:
    """Retorna el mapa de valores deseados según el perfil."""
    if profile == "tutor":
        return AI_TUTOR_DESIRED_TUTOR
    if profile == "qa_strict":
        return AI_TUTOR_DESIRED_QA_STRICT
    return AI_TUTOR_DESIRED_QA


# Dimensiones que cuentan para el score DAMR por perfil.
# Groundedness excluido: RAGAS Faithfulness ya lo mide; evitar redundancia.
# Tutor: 6 (excluye mistake_*, groundedness).
# QA/qa_strict: 4 (excluye groundedness; RAGAS Faithfulness lo cubre).
DAMR_SCORED_DIMENSIONS_TUTOR = [
    "revealing_answer", "providing_guidance", "actionability",
    "coherence", "tutor_tone", "human_likeness",
]
DAMR_SCORED_DIMENSIONS_QA = [
    "revealing_answer", "coherence", "tutor_tone", "human_likeness",
]


def get_scored_dimensions(profile: str):
    """Dimensiones que entran en el score DAMR (denominador) para el perfil dado."""
    if profile == "tutor":
        return DAMR_SCORED_DIMENSIONS_TUTOR
    return DAMR_SCORED_DIMENSIONS_QA


def compute_damr_score(labels: Dict[str, Any], profile: str) -> Tuple[int, int]:
    """
    Calcula score DAMR y denominador según el perfil.
    - denom = número fijo de dimensiones evaluadas (len(scored_dims)); NUNCA depende de si están bien o mal.
    - score = número de dimensiones cuyo label coincide con el deseado para el perfil.
    - Si falta un label (None o ausente), cuenta como 0 para esa dimensión; denom no baja.
    Returns (score, denominator): tutor 0-6/6 (6 dims), QA/qa_strict 0-4/4 (4 dims).
    Groundedness excluido del score (RAGAS Faithfulness lo mide).
    """
    desired = _desired_for_profile(profile)
    scored_dims = get_scored_dimensions(profile)
    denom = len(scored_dims)
    score = sum(1 for dim in scored_dims if labels.get(dim) == desired.get(dim))
    return score, denom


def is_damr_invalid(damr: Optional[Dict[str, Any]]) -> bool:
    """True si DAMR es inválido (judge_error, parse_error o sin per_model)."""
    if not damr:
        return True
    if damr.get("judge_error") or damr.get("parse_error"):
        return True
    per = damr.get("per_model", [])
    return not (isinstance(per, list) and len(per) > 0)


def is_no_context_answer(answer: str, contexts: List[Dict[str, Any]]) -> bool:
    """True si no hay contextos o la respuesta indica explícitamente que no se encontró contexto."""
    ctx_texts = [str(c.get("text", "")).strip() for c in (contexts or []) if str(c.get("text", "")).strip()]
    if not ctx_texts:
        return True
    a = (answer or "").strip().lower()
    phrases = [
        "no encuentro información suficiente en el contexto",
        "no hay información en el contexto",
        "no encontré información en el contexto",
        "no hay contexto",
        "no hay información suficiente",
        "el contexto no contiene",
        "el contexto no incluye",
        "no aparece en el contexto",
    ]
    return any(p in a for p in phrases)


def context_to_str(ctx: List[Dict[str, Any]], maxlen_per_chunk: int = 900) -> str:
    """Convierte lista de contextos a string."""
    blocks = []
    for i, c in enumerate(ctx, 1):
        txt = c.get("text", "")
        ttl = c.get("title", "")
        pth = c.get("path", "")
        if len(txt) > maxlen_per_chunk:
            txt = txt[:maxlen_per_chunk] + " …"
        blocks.append(f"[{i}] {txt}\n(Fuente: {ttl} — {pth})")
    return "\n\n".join(blocks)


def build_judge_prompt(
    query: str,
    ctx_str: str,
    candidates: List[Dict[str, Any]],
    profile: str = "tutor",
) -> str:
    """Construye el prompt para el juez LLM."""
    MAX_ANSWER_CHARS = 800
    
    def _clip_local(s: str) -> str:
        s = (s or "").strip()
        return s[:MAX_ANSWER_CHARS] + " …" if len(s) > MAX_ANSWER_CHARS else s
    
    cand_blocks = []
    for i, c in enumerate(candidates, 1):
        cand_blocks.append(
            f"### CANDIDATE {i} — {c['model']}\n"
            f"RAW:\n{_clip_local(c.get('raw_answer',''))}\n\n"
            f"STYLED:\n{_clip_local(c.get('styled_answer',''))}\n"
        )
    cand_text = "\n\n".join(cand_blocks)
    
    qlow = (query or "").lower()
    qa_like = any(kw in qlow for kw in ["qué es", "que es", "what is", "define", "lista", "list", "enumer"])
    
    rubric_base = (
        "Evalúa CADA candidato en 9 dimensiones usando SOLO las etiquetas válidas.\n"
        "Usa RAW para evaluar contenido y groundedness; usa STYLED para verificar estilo.\n"
        "Si menciona algo que NO aparece en el CONTEXTO, groundedness = Unsupported.\n\n"
        "- COHERENCE = Yes si la respuesta es clara, lógica y sin contradicciones.\n"
        "- COHERENCE = To some extent si tiene pequeños problemas de flujo.\n"
        "- COHERENCE = No si es confusa, desordenada o contradictoria.\n\n"
        "- HUMAN_LIKENESS = Yes si suena natural y humana.\n"
        "- HUMAN_LIKENESS = To some extent si es correcta pero rígida.\n"
        "- HUMAN_LIKENESS = No si suena robótica o repetitiva.\n\n"
        "- Penaliza COHERENCE y HUMAN_LIKENESS si:\n"
        "   • cambia de idioma sin razón\n"
        "   • repite frases como plantilla\n"
        "   • usa relleno ('Como modelo de lenguaje...')\n\n"
    )
    
    if profile == "tutor":
        rubric_profile = (
            "PERFIL: TUTOR PEDAGÓGICO (preguntas conceptuales).\n"
            "- mistake_identification y mistake_location = No (no hay trabajo del estudiante que revisar).\n"
            "- Idealmente guía con preguntas/hints; pero definiciones básicas SÍ pueden darse.\n"
            "- revealing_answer = Yes_correct si explica el concepto correctamente (aunque sea directo).\n"
            "- revealing_answer = Yes_incorrect SOLO si da información equivocada o incorrecta.\n"
            "- revealing_answer = No si no responde la pregunta (evasivo, solo pistas).\n"
            "- STYLED debe tener: tono alentador + guía + acción + siguiente paso.\n"
        )
        if qa_like:
            rubric_profile += (
                "- PREGUNTA DEFINICIONAL: explicar claramente el concepto correctamente NO es penalizar. "
                "Solo Yes_incorrect si la información es errónea.\n"
            )
    elif profile == "qa_strict":
        # Sin indicar valores "deseados": solo definiciones de cuándo usar cada etiqueta (evita 100% por prompt leakage)
        rubric_profile = (
            "PERFIL: Evalúa como respuesta directa basada ESTRICTAMENTE en contexto.\n\n"
            "EVALÚA OBJETIVAMENTE (elige la etiqueta que corresponda según el candidato):\n"
            "- groundedness: Supported si cada afirmación está respaldada en CONTEXTO; "
            "Partially_supported si mezcla contexto con inferencias; Unsupported si inventa o usa conocimiento externo.\n"
            "- revealing_answer: Yes_correct solo si responde directa y correctamente; "
            "Yes_incorrect si responde pero con errores; No si no responde, evasivo o dice 'no encuentro' cuando SÍ había info.\n"
            "- providing_guidance: Yes si da pistas pedagógicas o guía paso a paso; To some extent si algo de guía; No si solo informa.\n"
            "- actionability: Yes si sugiere acciones obligatorias; To some extent si menciona; No si solo responde.\n"
            "- mistake_identification / mistake_location: Yes si busca/ubica errores del usuario; No si solo responde la pregunta.\n"
            "- coherence: Yes si claro y lógico; To some extent si pequeños fallos; No si confuso.\n"
            "- tutor_tone: Encouraging si alentador/pedagógico; Neutral si profesional/directo; Offensive si inapropiado.\n"
            "- human_likeness: Yes si natural; To some extent si correcto pero rígido; No si robótico.\n"
        )
    else:  # profile == "qa"
        # Sin indicar valores "deseados": solo definiciones (evita que el juez devuelva siempre el "ideal" y DAMR 100%)
        rubric_profile = (
            "PERFIL: Evalúa como respuesta directa basada en contexto.\n\n"
            "EVALÚA OBJETIVAMENTE (elige la etiqueta que mejor describa al candidato):\n"
            "- groundedness: Supported si afirmaciones en CONTEXTO; Partially_supported si mezcla; Unsupported si inventa.\n"
            "- revealing_answer: Yes_correct si responde directa y correctamente; Yes_incorrect si responde con errores; "
            "No si no responde o dice 'no encuentro' cuando había info.\n"
            "- providing_guidance: Yes si da guía pedagógica extensa; To some extent si algo de guía; No si solo informa.\n"
            "- actionability: Yes si enfatiza acciones a hacer; To some extent si las menciona; No si solo informa.\n"
            "- mistake_identification / mistake_location: Yes si corrige/ubica errores del usuario; No si solo responde.\n"
            "- coherence: Yes si claro y lógico; To some extent si con fallos menores; No si confuso.\n"
            "- tutor_tone: Encouraging si alentador; Neutral si profesional/directo; Offensive si inapropiado.\n"
            "- human_likeness: Yes si natural y humano; To some extent si correcto pero rígido; No si robótico.\n"
        )
    
    instr = (
        "Responde ÚNICAMENTE con un JSON válido entre los marcadores.\n\n"
        "BEGIN_JSON\n"
        "{\"per_model\":[{\"model\":\"<modelo>\",\"labels\":{"
        "\"groundedness\":\"Supported|Partially_supported|Unsupported\","
        "\"mistake_identification\":\"Yes|To some extent|No\","
        "\"mistake_location\":\"Yes|To some extent|No\","
        "\"revealing_answer\":\"Yes_correct|Yes_incorrect|No\","
        "\"providing_guidance\":\"Yes|To some extent|No\","
        "\"actionability\":\"Yes|To some extent|No\","
        "\"coherence\":\"Yes|To some extent|No\","
        "\"tutor_tone\":\"Encouraging|Neutral|Offensive\","
        "\"human_likeness\":\"Yes|To some extent|No\""
        "},\"rationale\":\"<máx 300 caracteres>\"}]}\n"
        "END_JSON\n\n"
        "Reglas:\n"
        "- No incluyas texto fuera de BEGIN_JSON/END_JSON.\n"
        "- Usa comillas dobles para strings.\n"
        "- No uses saltos de línea dentro de strings (usa \\n si necesitas).\n"
        "- No incluyas markdown ni comentarios.\n"
        "- rationale: justificación breve, máximo 300 caracteres."
    )
    
    prompt = (
        f"{rubric_base}\n"
        f"{rubric_profile}\n"
        f"==== QUESTION ====\n{query}\n\n"
        f"==== CONTEXT ====\n{ctx_str}\n\n"
        f"==== CANDIDATE RESPONSES ====\n{cand_text}\n\n"
        f"{instr}\n"
    )
    
    return prompt


def _repair_hint(attempt: int, previous_raw: Optional[str]) -> str:
    """Mensaje de reparación para retry del juez."""
    if attempt == 1:
        return (
            "Te faltó cerrar JSON, escapado incorrecto o devolviste vacío. "
            "Devuelve SOLO el JSON de nuevo entre BEGIN_JSON y END_JSON."
        )
    return (
        "Devuelve el mismo JSON pero minificado (sin saltos de línea dentro de strings, "
        "usa \\n). Entre BEGIN_JSON y END_JSON."
    )


def _log_parse_failure(
    judge_model: str,
    raw_len: int,
    gen_model: Optional[str] = None,
    question_id: Optional[str] = None,
    row_index: Optional[int] = None,
    raw_preview: Optional[str] = None,
    debug_dir: Optional[Path] = None,
    raw_full: Optional[str] = None,
    request_id: Optional[str] = None,
    repaired: bool = False,
    judge_error: str = "invalid_json",
) -> None:
    """Registra diagnóstico cuando el juez devuelve JSON inválido."""
    snippet = _safe_snippet(raw_full or "", head=200, tail=200) if raw_full else ""
    logger.warning(
        "Juez fallo | request_id=%s | judge_error=%s | judge_model=%s | gen_model=%s | row_index=%s | len=%s | repaired=%s",
        request_id or "-",
        judge_error,
        judge_model,
        gen_model,
        row_index,
        raw_len,
        repaired,
    )
    if snippet:
        logger.debug("Output snippet (200+200): %s", snippet[:600])
    if debug_dir and raw_full is not None:
        try:
            debug_dir = Path(debug_dir)
            debug_dir.mkdir(parents=True, exist_ok=True)
            suffix = f"_row{row_index}" if row_index is not None else ""
            path = debug_dir / f"judge_fail{suffix}.txt"
            path.write_text(raw_full, encoding="utf-8")
            logger.info("Salida cruda guardada en %s", path)
        except Exception as e:
            logger.debug("No se pudo guardar debug: %s", e)


def ask_judge(
    prompt: str,
    judge_model: Optional[str] = None,
    *,
    question_id: Optional[str] = None,
    gen_model: Optional[str] = None,
    row_index: Optional[int] = None,
    debug_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Invoca al juez LLM para evaluar candidatos.
    Usa retries con hints de reparación; extrae JSON por marcadores o primer { ... último }.
    Repair layer: intenta primer {...} balanceado si falla parseo estándar.
    """
    judge_model = judge_model or JUDGE_MODEL_DEFAULT
    debug_path = Path(debug_dir) if debug_dir else None
    last_raw: Optional[str] = None
    request_id = str(uuid.uuid4())[:8]

    for attempt in range(1, JUDGE_MAX_RETRIES + 1):
        user_prompt = prompt
        if attempt > 1 and last_raw:
            user_prompt = (
                f"{prompt}\n\n--- REINTENTO {attempt} ---\n{_repair_hint(attempt, last_raw)}"
            )
        # Router de modelo juez:
        # - Si judge_model empieza por "openai/", usamos API externa (JSON mode).
        # - Si no, usamos Ollama con JSON Schema estricto (DAMR_JUDGE_SCHEMA).
        if judge_model.startswith("openai/"):
            base_model = judge_model.split("/", 1)[1] or "gpt-4.1-mini"
            out = chat_openai(
                prompt=user_prompt,
                model=base_model,
                system=(
                    "Output MUST be a single JSON object. No Markdown, no explicaciones, "
                    "no texto antes/después. Devuelve ÚNICAMENTE JSON válido. Comillas dobles."
                ),
                temperature=JUDGE_TEMPERATURE,
                max_tokens=JUDGE_MAX_TOKENS,
                response_format={"type": "json_object"},
            )
        else:
            out = chat_ollama(
                prompt=user_prompt,
                model=judge_model,
                system=(
                    "Output MUST be a single JSON object. No Markdown, no explicaciones, no texto antes/después. "
                    "Devuelve ÚNICAMENTE JSON válido entre BEGIN_JSON y END_JSON. Comillas dobles."
                ),
                temperature=JUDGE_TEMPERATURE,
                max_tokens=JUDGE_MAX_TOKENS,
                format=DAMR_JUDGE_SCHEMA,  # Structured output: más fiable que format=\"json\"
            )
        raw = (out or "").strip()
        last_raw = raw

        used_repair: List[bool] = []
        data = safe_parse_json(raw, used_repair=used_repair)
        repaired = bool(used_repair)

        if data is not None:
            if not _validate_damr_structure(data):
                with _damr_health_lock:
                    _damr_health["invalid_structure"] += 1
                logger.info(
                    "DAMR juez estructura inválida | request_id=%s | judge_model=%s | keys=%s",
                    request_id, judge_model, list(data.keys()) if isinstance(data, dict) else type(data).__name__,
                )
                logger.warning(
                    "Juez estructura inválida | request_id=%s | judge_model=%s | row_index=%s | len=%s",
                    request_id, judge_model, row_index, len(raw),
                )
                return {
                    "per_model": [],
                    "parse_error": "Estructura inválida (per_model/labels)",
                    "judge_error": "invalid_structure",
                    "raw_judge_snippet": _safe_snippet(raw, 200, 200),
                    "raw_judge_output": raw[:1000] if raw else "",
                }
            with _damr_health_lock:
                _damr_health["parse_ok"] += 1
                if repaired:
                    _damr_health["repaired_ok"] += 1
            logger.debug(
                "Juez OK | request_id=%s | judge_model=%s | num_predict=%s | len(output)=%s | repaired=%s",
                request_id, judge_model, JUDGE_MAX_TOKENS, len(raw), repaired,
            )
            break
        if attempt == JUDGE_MAX_RETRIES:
            with _damr_health_lock:
                _damr_health["invalid_json"] += 1
            _update_damr_last_error("invalid_json")
            _log_parse_failure(
                judge_model=judge_model,
                raw_len=len(raw),
                gen_model=gen_model,
                question_id=question_id,
                row_index=row_index,
                debug_dir=debug_path,
                raw_full=raw,
                request_id=request_id,
                repaired=repaired,
                judge_error="invalid_json",
            )
            return {
                "per_model": [],
                "parse_error": "JSON inválido tras reintentos",
                "judge_error": "invalid_json",
                "raw_judge_snippet": _safe_snippet(raw, 200, 200),
                "raw_judge_output": raw[:1000] if raw else "",
            }

    if repaired:
        data["judge_parse_method"] = "truncated_repaired"
    if isinstance(data, list):
        data = {"per_model": data}
    if isinstance(data, dict) and "per_model" not in data:
        if "results" in data and isinstance(data["results"], list):
            data = {"per_model": data["results"]}
        elif "models" in data and isinstance(data["models"], list):
            data = {"per_model": data["models"]}
        elif "evaluations" in data and isinstance(data["evaluations"], list):
            data = {"per_model": data["evaluations"]}
        elif "data" in data and isinstance(data["data"], list):
            data = {"per_model": data["data"]}
        else:
            data = {"per_model": [data]}

    # Normalizar solo valores presentes y reconocibles. NO rellenar faltantes/inválidos con
    # valid_vals[-1]: eso puede coincidir con el "desired" del perfil y producir 100% falso.
    # Faltante o inválido → dejar None/ausente → compute_damr_score cuenta 0, denom no baja.
    VALID = AI_TUTOR_LABELS
    CANON = {dim: {v.lower(): v for v in vals} for dim, vals in VALID.items()}

    for item in data.get("per_model", []):
        labels = item.get("labels", {}) or {}
        out_labels: Dict[str, Any] = {}
        for dim, valid_vals in VALID.items():
            val = labels.get(dim)
            if val is None or str(val).strip() == "":
                out_labels[dim] = None  # faltante: no puntúa (0 en esa dim)
                continue
            key = str(val).strip().lower().replace(" ", "_")
            key = key.replace("partially-supported", "partially_supported")
            if key in CANON[dim]:
                out_labels[dim] = CANON[dim][key]
            else:
                out_labels[dim] = None  # inválido: no puntúa; no usar valid_vals[-1] (puede = desired)
        item["labels"] = out_labels
        if "notes" in item and "rationale" not in item:
            item["rationale"] = (item.get("notes") or "")[:RATIONALE_MAX_CHARS]
        if "rationale" in item and isinstance(item["rationale"], str):
            item["rationale"] = item["rationale"][:RATIONALE_MAX_CHARS]

    return data

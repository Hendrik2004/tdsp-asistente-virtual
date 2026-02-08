from __future__ import annotations
from dataclasses import dataclass
import os

# =========================
# Modelos (Ollama)
# =========================

# Modelo de embeddings (Ollama)
EMBED_MODEL = os.getenv("AVD_RAG_EMBED_MODEL", "nomic-embed-text")

# Modelo generativo (RAG)
GEN_MODEL_DEFAULT = os.getenv("AVD_RAG_GEN_MODEL", "mistral-nemo:latest")

# Modelo evaluador (LLM-as-Judge / RAGAS). Para usar gpt-4o-mini por defecto: AVD_RAG_JUDGE_MODEL=openai/gpt-4o-mini
JUDGE_MODEL_DEFAULT = os.getenv("AVD_RAG_JUDGE_MODEL", "mistral-nemo:latest")

# Candidatos (si se hace benchmarking por múltiples modelos)
# Incluye modelos Ollama y modelos externos (prefijo "openai/").
CANDIDATE_GEN_MODELS = [
    "mistral-nemo:latest",
    "minimax-m2:cloud",
    "incept5/llama3.1-claude:latest",
    "deepseek-r1:14b",
    "llama2:13b",
    "qwen2.5:7b-instruct",
    "gpt-oss:20b",
    "Eomer/gpt-3.5-turbo",
    "Eomer/llama3",
    # Modelos externos OpenAI (requiere OPENAI_API_KEY configurada)
    "openai/gpt-4.1-mini",
    "openai/gpt-4o-mini",
]

# =========================
# Runtime (Ollama)
# =========================

@dataclass(frozen=True)
class OllamaRuntimeConfig:
    """
    Parámetros de ejecución centralizados.
    Se pueden sobreescribir por variables de entorno.
    """
    base_url: str = os.getenv("AVD_RAG_OLLAMA_URL", "http://127.0.0.1:11434")
    timeout_s: int = int(os.getenv("AVD_RAG_OLLAMA_TIMEOUT", "600"))  # 10 minutos por defecto

    # Generación
    temperature: float = float(os.getenv("AVD_RAG_TEMPERATURE", "0.2"))
    top_p: float = float(os.getenv("AVD_RAG_TOP_P", "0.9"))
    max_tokens: int = int(os.getenv("AVD_RAG_MAX_TOKENS", "1024"))

    # Embeddings
    embed_batch_size: int = int(os.getenv("AVD_RAG_EMBED_BATCH", "32"))


RUNTIME = OllamaRuntimeConfig()

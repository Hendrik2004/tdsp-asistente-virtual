"""
Script de evaluación del sistema RAG.
Permite evaluar preguntas con RAGAS y LLM-as-a-Judge.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# Agregar src al path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from avd_rag.utils.logging import get_logger, configure_logging
from avd_rag.rag import rag_query
from avd_rag.evaluation import (
    compute_ragas_metrics_for_pipeline,
    ask_judge,
    build_judge_prompt,
    context_to_str,
    _desired_for_profile,
)
from avd_rag.config.models import GEN_MODEL_DEFAULT, CANDIDATE_GEN_MODELS, JUDGE_MODEL_DEFAULT

logger = get_logger("scripts.evaluation")


def evaluate_single_question(
    question: str,
    model: str = GEN_MODEL_DEFAULT,
    profile: str = "tutor",
    k: int = 6,
    use_ragas: bool = True,
    use_judge: bool = False,
    ground_truth: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evalúa una pregunta individual.
    
    Returns:
        Dict con resultados completos de evaluación
    """
    logger.info(f"Evaluando pregunta: {question[:80]}...")
    
    # Ejecutar RAG
    result = rag_query(
        query=question,
        model=model,
        k=k,
        profile=profile,
    )
    
    answer = result.get("styled_answer", result.get("raw_answer", ""))
    contexts = result.get("context", [])
    
    # Métricas RAGAS
    ragas_metrics = {}
    if use_ragas:
        try:
            ragas_metrics = compute_ragas_metrics_for_pipeline(
                question=question,
                answer=answer,
                contexts=contexts,
                ground_truth=ground_truth,
            )
            logger.info(f"Métricas RAGAS: {ragas_metrics}")
        except Exception as e:
            logger.warning(f"Error calculando RAGAS: {e}")
    
    # LLM-as-a-Judge
    judge_result = {}
    if use_judge:
        try:
            ctx_str = context_to_str(contexts)
            candidates = [{
                "model": model,
                "raw_answer": result.get("raw_answer", ""),
                "styled_answer": answer,
            }]
            judge_prompt = build_judge_prompt(question, ctx_str, candidates, profile=profile)
            judge_result = ask_judge(judge_prompt, judge_model=JUDGE_MODEL_DEFAULT)
            logger.info(f"Judge result: {judge_result}")
        except Exception as e:
            logger.warning(f"Error en LLM-as-a-Judge: {e}")
    
    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ragas_metrics": ragas_metrics,
        "judge_result": judge_result,
        "elapsed_sec": result.get("elapsed_sec", 0),
        "model": model,
        "profile": profile,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="TDSP | Evaluation (RAGAS + LLM-as-a-Judge)"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Pregunta a evaluar"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=GEN_MODEL_DEFAULT,
        help=f"Modelo a usar (default: {GEN_MODEL_DEFAULT})"
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=["tutor", "qa", "qa_strict"],
        default="tutor",
        help="Perfil de respuesta"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=6,
        help="Número de chunks a recuperar"
    )
    parser.add_argument(
        "--no-ragas",
        action="store_true",
        help="No calcular métricas RAGAS"
    )
    parser.add_argument(
        "--use-judge",
        action="store_true",
        help="Usar LLM-as-a-Judge"
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        help="Ground truth para evaluación"
    )
    args = parser.parse_args()
    
    configure_logging(level=20)  # INFO
    
    if not args.question:
        logger.error("Debes proporcionar una pregunta con --question")
        return 1
    
    try:
        result = evaluate_single_question(
            question=args.question,
            model=args.model,
            profile=args.profile,
            k=args.k,
            use_ragas=not args.no_ragas,
            use_judge=args.use_judge,
            ground_truth=args.ground_truth,
        )
        
        # Mostrar resultados
        print("\n" + "=" * 60)
        print("RESULTADOS DE EVALUACIÓN")
        print("=" * 60)
        print(f"\nPregunta: {result['question']}")
        print(f"Modelo: {result['model']}")
        print(f"Perfil: {result['profile']}")
        print(f"Tiempo: {result['elapsed_sec']:.2f}s")
        
        print("\n" + "-" * 60)
        print("RESPUESTA:")
        print("-" * 60)
        print(result['answer'])
        
        if result.get('ragas_metrics'):
            print("\n" + "-" * 60)
            print("MÉTRICAS RAGAS:")
            print("-" * 60)
            for metric, value in result['ragas_metrics'].items():
                print(f"  {metric}: {value:.3f}")
        
        if result.get('judge_result'):
            print("\n" + "-" * 60)
            print("LLM-AS-A-JUDGE:")
            print("-" * 60)
            for item in result['judge_result'].get('per_model', []):
                print(f"  Modelo: {item.get('model')}")
                labels = item.get('labels', {})
                for dim, val in labels.items():
                    print(f"    {dim}: {val}")
        
        print("\n" + "=" * 60)
        
        return 0
        
    except Exception as e:
        logger.exception(f"Error en evaluación: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""
Tests unitarios para avd_rag.evaluation.ragas_metrics.

Cubre: select_metrics (perfiles tutor/qa, con/sin reference, HAS_RAGAS=False),
sin contextos, sin ground_truth, con ground_truth, HAS_RAGAS=False,
normalización de métricas >1 a escala 0-1, metadata en salida, excepción en evaluate().

Ejecutar desde la raíz del proyecto (pytest 8+ usa pythonpath en pyproject.toml):
  python -m pytest tests/avd_rag/evaluation/test_ragas_metrics.py -v
Si el módulo avd_rag no se encuentra: PYTHONPATH=src python -m pytest ...
"""
from __future__ import annotations

import unittest
from unittest.mock import patch, MagicMock

# Importar después de posible patch de HAS_RAGAS para algunos tests
import avd_rag.evaluation.ragas_metrics as ragas_metrics


class TestSelectMetrics(unittest.TestCase):
    """Tests para select_metrics(profile, has_reference)."""

    def test_select_metrics_tutor_with_reference(self):
        if not ragas_metrics.HAS_RAGAS:
            self.skipTest("RAGAS no instalado")
        metrics_list, msg = ragas_metrics.select_metrics("tutor", True)
        self.assertGreater(len(metrics_list), 0)
        self.assertTrue(
            "retrieval" in msg.lower() or "context_precision" in msg.lower(),
            msg=f"mensaje esperado sobre retrieval/context_precision: {msg!r}",
        )

    def test_select_metrics_tutor_without_reference(self):
        if not ragas_metrics.HAS_RAGAS:
            self.skipTest("RAGAS no instalado")
        metrics_list, msg = ragas_metrics.select_metrics("tutor", False)
        self.assertGreater(len(metrics_list), 0)
        self.assertTrue(
            "faithfulness" in msg.lower() or "answer_relevancy" in msg.lower(),
            msg=f"mensaje esperado sobre faithfulness/answer_relevancy: {msg!r}",
        )

    def test_select_metrics_qa_with_reference(self):
        if not ragas_metrics.HAS_RAGAS:
            self.skipTest("RAGAS no instalado")
        metrics_list, msg = ragas_metrics.select_metrics("qa", True)
        self.assertGreater(len(metrics_list), 0)
        self.assertTrue(
            "ground_truth" in msg.lower() or "Todas" in msg,
            msg=f"mensaje esperado sobre ground_truth/Todas: {msg!r}",
        )

    def test_select_metrics_qa_without_reference(self):
        if not ragas_metrics.HAS_RAGAS:
            self.skipTest("RAGAS no instalado")
        metrics_list, msg = ragas_metrics.select_metrics("qa", False)
        self.assertEqual(len(metrics_list), 2)

    def test_select_metrics_when_ragas_unavailable(self):
        """Con HAS_RAGAS=False, select_metrics devuelve lista vacía y mensaje."""
        with patch.object(ragas_metrics, "HAS_RAGAS", False):
            metrics_list, msg = ragas_metrics.select_metrics("qa", True)
        self.assertEqual(metrics_list, [])
        self.assertIn("no disponible", msg.lower())


class TestComputeRagasNoContexts(unittest.TestCase):
    """Sin contextos debe devolver dict con _meta y num_contexts=0."""

    def test_no_contexts_returns_early(self):
        out = ragas_metrics.compute_ragas_metrics_for_pipeline(
            question="¿Qué es X?",
            answer="X es algo.",
            contexts=[],
        )
        self.assertIn("ragas_available", out)
        self.assertIn("_meta", out)
        self.assertEqual(out["_meta"]["num_contexts"], 0)

    def test_contexts_with_empty_text_filtered(self):
        out = ragas_metrics.compute_ragas_metrics_for_pipeline(
            question="¿Qué es X?",
            answer="X es algo.",
            contexts=[{"text": ""}, {"title": "y", "path": "/a"}],
        )
        self.assertIn("_meta", out)
        self.assertEqual(out["_meta"]["num_contexts"], 0)


class TestComputeRagasNormalization(unittest.TestCase):
    """Métricas >1 deben normalizarse a 0-1."""

    @patch.object(ragas_metrics, "evaluate")
    @patch.object(ragas_metrics, "build_ragas_llm_ollama")
    @patch.object(ragas_metrics, "build_ragas_embeddings_ollama")
    def test_metrics_above_one_normalized(self, mock_emb, mock_llm, mock_evaluate):
        if not ragas_metrics.HAS_RAGAS:
            self.skipTest("RAGAS no instalado")
        import pandas as pd
        # Simular resultado con valores en escala 0-100
        mock_evaluate.return_value.to_pandas.return_value = pd.DataFrame([{
            "faithfulness": 85.0,
            "answer_relevancy": 90.0,
            "context_precision": 70.0,
            "context_recall": 95.0,
        }])
        out = ragas_metrics.compute_ragas_metrics_for_pipeline(
            question="¿Qué es X?",
            answer="X es algo.",
            contexts=[{"text": "X es un concepto importante."}],
        )
        self.assertIn("faithfulness", out)
        self.assertLessEqual(out["faithfulness"], 1.0)
        self.assertGreaterEqual(out["faithfulness"], 0.0)
        # 85.0 debería normalizarse a 0.85
        self.assertAlmostEqual(out["faithfulness"], 0.85, places=2)


class TestComputeRagasUnavailable(unittest.TestCase):
    """Cuando HAS_RAGAS=False, devolver ragas_available=False."""

    def test_returns_ragas_available_false_when_not_available(self):
        with patch.object(ragas_metrics, "HAS_RAGAS", False):
            out = ragas_metrics.compute_ragas_metrics_for_pipeline(
                question="¿Qué es X?",
                answer="X es algo.",
                contexts=[{"text": "X es un concepto."}],
            )
        self.assertEqual(out.get("ragas_available"), False)


class TestMetadataInOutput(unittest.TestCase):
    """La salida debe incluir _meta con profile, has_reference, num_contexts."""

    @patch.object(ragas_metrics, "evaluate")
    @patch.object(ragas_metrics, "build_ragas_llm_ollama")
    @patch.object(ragas_metrics, "build_ragas_embeddings_ollama")
    def test_output_contains_meta(self, mock_emb, mock_llm, mock_evaluate):
        if not ragas_metrics.HAS_RAGAS:
            self.skipTest("RAGAS no instalado")
        import pandas as pd
        mock_evaluate.return_value.to_pandas.return_value = pd.DataFrame([{
            "faithfulness": 0.8,
            "answer_relevancy": 0.7,
        }])
        out = ragas_metrics.compute_ragas_metrics_for_pipeline(
            question="P?",
            answer="A.",
            contexts=[{"text": "ctx"}],
            ground_truth="GT",
            profile="qa",
        )
        self.assertIn("_meta", out)
        self.assertEqual(out["_meta"]["profile"], "qa")
        self.assertTrue(out["_meta"]["has_reference"])
        self.assertEqual(out["_meta"]["num_contexts"], 1)


class TestComputeRagasEvaluateError(unittest.TestCase):
    """Si evaluate() lanza excepción, el resultado incluye _meta.evaluate_error."""

    @patch.object(ragas_metrics, "evaluate")
    @patch.object(ragas_metrics, "build_ragas_llm_ollama")
    @patch.object(ragas_metrics, "build_ragas_embeddings_ollama")
    def test_evaluate_exception_returns_meta_with_error(self, mock_emb, mock_llm, mock_evaluate):
        if not ragas_metrics.HAS_RAGAS:
            self.skipTest("RAGAS no instalado")
        mock_evaluate.side_effect = Exception("ragas evaluate failed")
        out = ragas_metrics.compute_ragas_metrics_for_pipeline(
            question="P?",
            answer="A.",
            contexts=[{"text": "ctx"}],
            profile="qa",
        )
        self.assertIn("_meta", out)
        self.assertIn("evaluate_error", out["_meta"])
        self.assertIn("ragas evaluate failed", out["_meta"]["evaluate_error"])

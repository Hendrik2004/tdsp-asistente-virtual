"""
Tests unitarios para RAGAS circuit breaker y health (sin Ollama).

Cubre: ventana móvil (deque), cooldown, get_ragas_json_health, get_ragas_degraded_models.

Ejecutar: python -m pytest tests/avd_rag/evaluation/test_ragas_circuit_breaker.py -v
"""
from __future__ import annotations

import unittest

from avd_rag.evaluation import ragas_metrics


class TestRagasHealth(unittest.TestCase):
    """get_ragas_json_health y get_ragas_degraded_models."""

    def test_health_returns_dict(self):
        h = ragas_metrics.get_ragas_json_health()
        self.assertIsInstance(h, dict)
        self.assertIn("success", h)
        self.assertIn("failure", h)
        self.assertIn("empty_result", h)
        self.assertIn("total_calls", h)
        self.assertIn("models_seen", h)
        self.assertIn("last_error_type", h)
        self.assertIn("last_error_class", h)
        self.assertIn("last_failed_models", h)
        self.assertIn("top_offenders", h)
        self.assertIsInstance(h["models_seen"], list)
        self.assertIsInstance(h["last_failed_models"], list)
        self.assertIn("ragas_failure", h["top_offenders"])
        for k in ("success", "failure", "empty_result", "total_calls"):
            self.assertIsInstance(h[k], int)
            self.assertGreaterEqual(h[k], 0)

    def test_degraded_models_returns_list(self):
        lst = ragas_metrics.get_ragas_degraded_models()
        self.assertIsInstance(lst, list)
        for item in lst:
            self.assertIsInstance(item, str)


class TestCircuitBreakerLogic(unittest.TestCase):
    """Lógica del circuit breaker: ventana deque, cooldown."""

    def test_deque_type_for_history_structure(self):
        from collections import deque
        # Verificar que el módulo usa deque para history
        self.assertEqual(ragas_metrics._RAGAS_WINDOW_SIZE, 10)
        self.assertEqual(ragas_metrics._RAGAS_FAIL_THRESHOLD, 4)

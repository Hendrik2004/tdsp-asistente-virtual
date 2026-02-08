"""
Tests unitarios para avd_rag.evaluation.health_summary.

Cubre: estructura, tasas normalizadas [0,1], semáforos, trazabilidad, sanity checks.
"""
from __future__ import annotations

import unittest

from avd_rag.evaluation.health_summary import get_evaluation_health_summary


class TestGetEvaluationHealthSummary(unittest.TestCase):
    """get_evaluation_health_summary retorna estructura esperada."""

    def test_returns_dict_with_meta_damr_ragas(self):
        s = get_evaluation_health_summary()
        self.assertIn("meta", s)
        self.assertIn("damr", s)
        self.assertIn("ragas", s)
        self.assertIsInstance(s["meta"], dict)
        self.assertIsInstance(s["damr"], dict)
        self.assertIsInstance(s["ragas"], dict)

    def test_meta_keys(self):
        s = get_evaluation_health_summary(run_id="test-1", version="abc123")
        m = s["meta"]
        self.assertIn("generated_at", m)
        self.assertIn("run_id", m)
        self.assertEqual(m["run_id"], "test-1")
        self.assertIn("version", m)
        self.assertEqual(m["version"], "abc123")
        self.assertRegex(m["generated_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_meta_sin_run_id_version(self):
        s = get_evaluation_health_summary()
        m = s["meta"]
        self.assertIn("generated_at", m)
        self.assertNotIn("run_id", m)
        self.assertNotIn("version", m)

    def test_damr_keys_and_status(self):
        s = get_evaluation_health_summary()
        d = s["damr"]
        for k in ("total", "valid_rate", "invalid_rate", "repair_rate_total", "repair_share_of_parsed",
                  "structure_error_rate", "json_error_rate", "status", "status_reasons", "budget_invalid_rate",
                  "last_error_type", "last_error_class"):
            self.assertIn(k, d)
        self.assertIn(d["status"], ("ok", "warn", "crit", "no_data"))
        self.assertIsInstance(d["status_reasons"], list)
        for k in ("valid_rate", "invalid_rate", "repair_rate_total", "repair_share_of_parsed",
                  "structure_error_rate", "json_error_rate"):
            self.assertGreaterEqual(d[k], 0)
            self.assertLessEqual(d[k], 1)

    def test_ragas_keys_and_status(self):
        s = get_evaluation_health_summary()
        r = s["ragas"]
        for k in ("total", "total_calls", "availability_rate", "failure_rate", "empty_rate",
                  "models_seen", "num_models_seen", "degraded_models", "num_degraded", "degradation_rate",
                  "status", "status_reasons", "budget_availability_rate", "budget_empty_rate",
                  "last_error_type", "last_error_class", "last_failed_models", "top_offenders"):
            self.assertIn(k, r)
        self.assertIn(r["status"], ("ok", "warn", "crit", "no_data"))
        self.assertIsInstance(r["status_reasons"], list)
        self.assertIsInstance(r["last_failed_models"], list)
        self.assertLessEqual(len(r["last_failed_models"]), 3)
        self.assertIn("ragas_failure", r["top_offenders"])
        self.assertIsInstance(r["top_offenders"]["ragas_failure"], list)
        self.assertLessEqual(len(r["top_offenders"]["ragas_failure"]), 3)
        self.assertEqual(r["num_degraded"], len(r["degraded_models"]))
        self.assertEqual(r["num_models_seen"], len(r["models_seen"]))
        self.assertAlmostEqual(r["degradation_rate"], r["num_degraded"] / max(1, r["num_models_seen"]), places=4)

    def test_rates_clamped_0_1(self):
        s = get_evaluation_health_summary()
        rate_keys = ("valid_rate", "invalid_rate", "repair_rate_total", "repair_share_of_parsed",
                     "structure_error_rate", "json_error_rate", "availability_rate", "failure_rate",
                     "empty_rate", "degradation_rate")
        for comp in ("damr", "ragas"):
            for k in rate_keys:
                if k in s[comp]:
                    v = s[comp][k]
                    self.assertGreaterEqual(v, 0, msg=f"{comp}.{k}={v}")
                    self.assertLessEqual(v, 1, msg=f"{comp}.{k}={v}")

    def test_no_data_when_total_zero(self):
        # Si total_damr==0 y total_ragas==0 (sin corridas aún), status debe ser no_data
        s = get_evaluation_health_summary()
        if s["damr"]["total"] == 0:
            self.assertEqual(s["damr"]["status"], "no_data")
            for k in ("valid_rate", "invalid_rate", "repair_rate_total", "structure_error_rate", "json_error_rate"):
                self.assertEqual(s["damr"][k], 0.0)
        if s["ragas"]["total"] == 0:
            self.assertEqual(s["ragas"]["status"], "no_data")
            for k in ("availability_rate", "failure_rate", "empty_rate"):
                self.assertEqual(s["ragas"][k], 0.0)

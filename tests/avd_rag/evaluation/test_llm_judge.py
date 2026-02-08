"""
Tests unitarios para avd_rag.evaluation.llm_judge (sin Ollama).

Cubre: extract_json_block, _extract_first_complete_json (string-aware),
_validate_damr_structure, _safe_snippet, get_damr_json_health.

Ejecutar: python -m pytest tests/avd_rag/evaluation/test_llm_judge.py -v
"""
from __future__ import annotations

import unittest

from avd_rag.evaluation.llm_judge import (
    extract_json_block,
    _extract_first_complete_json,
    safe_parse_json,
    _validate_damr_structure,
    _safe_snippet,
    get_damr_json_health,
)


class TestExtractJsonBlock(unittest.TestCase):
    """Tests para extract_json_block (marcadores y heurística)."""

    def test_markers_begin_end(self):
        text = "BEGIN_JSON\n{\"a\": 1}\nEND_JSON"
        out = extract_json_block(text)
        self.assertEqual(out, '{"a": 1}')

    def test_heuristic_first_last_brace(self):
        text = "prosa antes {\"x\": 2} prosa después"
        out = extract_json_block(text)
        self.assertEqual(out, '{"x": 2}')

    def test_empty_returns_none(self):
        self.assertIsNone(extract_json_block(""))
        self.assertIsNone(extract_json_block("   "))


class TestExtractFirstCompleteJsonStringAware(unittest.TestCase):
    """Extractor debe ignorar llaves dentro de strings."""

    def test_braces_inside_double_quotes_ignored(self):
        text = '{"reason": "esto {no} debería contar", "score": 0.8}'
        out = _extract_first_complete_json(text)
        self.assertIsNotNone(out)
        import json
        self.assertEqual(json.loads(out)["score"], 0.8)

    def test_braces_inside_single_quotes_ignored(self):
        text = "{'reason': 'texto {a} b', 'val': 1}"
        out = _extract_first_complete_json(text)
        self.assertIsNotNone(out)

    def test_escaped_quote_in_string(self):
        text = '{"reason": "texto \\" con comillas", "val": 1}'
        out = _extract_first_complete_json(text)
        self.assertIsNotNone(out)

    def test_valid_json_followed_by_prose(self):
        text = '{"a": 1} y más texto que no importa'
        out = _extract_first_complete_json(text)
        self.assertEqual(out, '{"a": 1}')

    def test_prose_followed_by_json(self):
        text = 'Explicación: {"b": 2}'
        out = _extract_first_complete_json(text)
        self.assertEqual(out, '{"b": 2}')

    def test_truncated_json_incomplete(self):
        text = '{"per_model": [{"model": "m1", "labels": {'
        out = _extract_first_complete_json(text)
        self.assertIsNone(out)

    def test_nested_object(self):
        text = '{"outer": {"inner": 1}}'
        out = _extract_first_complete_json(text)
        self.assertIsNotNone(out)
        import json
        self.assertEqual(json.loads(out)["outer"]["inner"], 1)


class TestSafeParseJson(unittest.TestCase):
    """safe_parse_json con repair layer."""

    def test_standard_extract_works(self):
        text = '{"per_model": [{"model": "m1", "labels": {}}]}'
        out = safe_parse_json(text)
        self.assertIsNotNone(out)
        self.assertIn("per_model", out)

    def test_repair_used_for_truncated(self):
        text = 'prosa {"per_model": [{"model":"x","labels":{}}]}'
        used = []
        out = safe_parse_json(text, used_repair=used)
        self.assertIsNotNone(out)
        self.assertIn("per_model", out)

    def test_returns_none_on_invalid(self):
        self.assertIsNone(safe_parse_json("not json at all"))
        self.assertIsNone(safe_parse_json("{incomplete"))


class TestValidateDamrStructure(unittest.TestCase):
    """_validate_damr_structure: per_model, labels."""

    def test_valid_structure(self):
        data = {"per_model": [{"model": "m1", "labels": {"coherence": "Yes"}}]}
        self.assertTrue(_validate_damr_structure(data))

    def test_per_model_missing(self):
        self.assertFalse(_validate_damr_structure({"other": []}))
        self.assertFalse(_validate_damr_structure({}))

    def test_per_model_empty_list(self):
        self.assertFalse(_validate_damr_structure({"per_model": []}))

    def test_labels_missing(self):
        data = {"per_model": [{"model": "m1"}]}
        self.assertFalse(_validate_damr_structure(data))

    def test_labels_not_dict(self):
        data = {"per_model": [{"model": "m1", "labels": "string"}]}
        self.assertFalse(_validate_damr_structure(data))

    def test_not_dict(self):
        self.assertFalse(_validate_damr_structure([]))
        self.assertFalse(_validate_damr_structure("x"))


class TestSafeSnippet(unittest.TestCase):
    """_safe_snippet: sanitiza y recorta."""

    def test_short_text_returns_truncated(self):
        s = _safe_snippet("a" * 100, head=50, tail=20)
        self.assertLessEqual(len(s), 100)

    def test_long_text_has_truncated_marker(self):
        s = _safe_snippet("x" * 500, head=50, tail=50)
        self.assertIn("[truncado]", s)

    def test_control_chars_removed(self):
        s = _safe_snippet("hello\x00\x01world\x7f")
        self.assertNotIn("\x00", s)
        self.assertNotIn("\x01", s)


class TestDamrJsonHealth(unittest.TestCase):
    """get_damr_json_health retorna dict con contadores."""

    def test_returns_dict_with_expected_keys(self):
        h = get_damr_json_health()
        self.assertIn("parse_ok", h)
        self.assertIn("repaired_ok", h)
        self.assertIn("invalid_structure", h)
        self.assertIn("invalid_json", h)
        for v in h.values():
            self.assertIsInstance(v, int)
            self.assertGreaterEqual(v, 0)

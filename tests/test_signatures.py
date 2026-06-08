"""Tests for DSPy signatures and modules."""

from __future__ import annotations

import pytest

from src.signatures import ClassifyIntent, DetectAmbiguity, ReformulateQuery
from src.modules import ClassifierModule, DetectorModule, ReformulatorModule
from src.utils import INTENT_CLASSES, is_valid_intent, normalize_intent, VALID_INTENTS


class TestSignatures:
    """Test that signatures have the expected fields via Pydantic model_fields (DSPy v3)."""

    def test_classify_intent_has_required_fields(self):
        """ClassifyIntent should have query input and intent + confidence outputs."""
        fields = ClassifyIntent.model_fields
        input_fields = {
            name for name, f in fields.items()
            if f.json_schema_extra.get("__dspy_field_type") == "input"
        }
        output_fields = {
            name for name, f in fields.items()
            if f.json_schema_extra.get("__dspy_field_type") == "output"
        }
        assert "query" in input_fields
        assert "intent" in output_fields
        assert "confidence" in output_fields

    def test_detect_ambiguity_has_required_fields(self):
        """DetectAmbiguity should have query input and is_ambiguous + missing_context outputs."""
        fields = DetectAmbiguity.model_fields
        input_fields = {
            name for name, f in fields.items()
            if f.json_schema_extra.get("__dspy_field_type") == "input"
        }
        output_fields = {
            name for name, f in fields.items()
            if f.json_schema_extra.get("__dspy_field_type") == "output"
        }
        assert "query" in input_fields
        assert "is_ambiguous" in output_fields
        assert "missing_context" in output_fields

    def test_reformulate_query_has_required_fields(self):
        """ReformulateQuery should have original_query + intent inputs and reformulated_query + reason outputs."""
        fields = ReformulateQuery.model_fields
        input_fields = {
            name for name, f in fields.items()
            if f.json_schema_extra.get("__dspy_field_type") == "input"
        }
        output_fields = {
            name for name, f in fields.items()
            if f.json_schema_extra.get("__dspy_field_type") == "output"
        }
        assert "original_query" in input_fields
        assert "intent" in input_fields
        assert "reformulated_query" in output_fields
        assert "reformulation_reason" in output_fields


class TestModules:
    """Test that modules can be instantiated."""

    def test_classifier_module_instantiates(self):
        module = ClassifierModule()
        assert module is not None

    def test_detector_module_instantiates(self):
        module = DetectorModule()
        assert module is not None

    def test_reformulator_module_instantiates(self):
        module = ReformulatorModule()
        assert module is not None


class TestUtils:
    """Test utility functions."""

    def test_intent_classes_complete(self):
        """All 7 intent classes should be present."""
        assert len(INTENT_CLASSES) == 7
        expected = {"factual", "opinion", "code", "creative", "ambiguous", "off_topic", "unclear"}
        assert set(INTENT_CLASSES) == expected

    def test_is_valid_intent_true_cases(self):
        """Valid intent strings should return True."""
        for intent in INTENT_CLASSES:
            assert is_valid_intent(intent) is True
            assert is_valid_intent(intent.upper()) is True
            assert is_valid_intent(f"  {intent}  ") is True

    def test_is_valid_intent_false_cases(self):
        """Invalid intent strings should return False."""
        assert is_valid_intent("") is False
        assert is_valid_intent("unknown") is False
        assert is_valid_intent("FACTUAL_EXTENDED") is False
        assert is_valid_intent("  ") is False

    def test_normalize_intent(self):
        """normalize_intent should lowercase and strip whitespace."""
        assert normalize_intent("  Factual  ") == "factual"
        assert normalize_intent("OFF_TOPIC") == "off_topic"
        assert normalize_intent("code") == "code"

    def test_valid_intents_set(self):
        """VALID_INTENTS should contain all 7 classes."""
        assert VALID_INTENTS == {
            "factual", "opinion", "code", "creative",
            "ambiguous", "off_topic", "unclear",
        }

"""Tests for evaluation metrics and functions."""

from __future__ import annotations

import pytest

from src.metrics import (
    classification_accuracy,
    classification_f1_score,
    ambiguity_detection_accuracy,
    reformulation_quality,
    reformulation_length_sanity,
)


class TestClassificationMetrics:
    """Test classification evaluation metrics."""

    def test_exact_intent_match_returns_true(self):
        """When intent matches exactly, accuracy should return True."""
        # Use a mock-like object (attrdict)
        class MockExample:
            intent = "factual"
            confidence = 0.9

        class MockPred:
            intent = "factual"
            confidence = 0.92

        assert classification_accuracy(MockExample(), MockPred()) is True

    def test_intent_mismatch_returns_false(self):
        """When intent doesn't match, accuracy should return False."""
        class Ex:
            intent = "factual"
            confidence = 0.9

        class Pred:
            intent = "opinion"
            confidence = 0.9

        assert classification_accuracy(Ex(), Pred()) is False

    def test_confidence_outside_tolerance_returns_false(self):
        """When confidence diff > tolerance, accuracy should return False."""
        class Ex:
            intent = "factual"
            confidence = 0.9

        class Pred:
            intent = "factual"
            confidence = 0.3  # diff = 0.6, outside tolerance of 0.15

        assert classification_accuracy(Ex(), Pred()) is False

    def test_f1_score_perfect_match(self):
        """F1 score should be 1.0 on exact match."""
        class Ex:
            intent = "code"

        class Pred:
            intent = "code"

        assert classification_f1_score(Ex(), Pred()) == 1.0

    def test_f1_score_mismatch(self):
        """F1 score should be 0.0 on mismatch."""
        class Ex:
            intent = "code"

        class Pred:
            intent = "creative"

        assert classification_f1_score(Ex(), Pred()) == 0.0


class TestAmbiguityMetrics:
    """Test ambiguity detection metrics."""

    def test_ambiguity_both_ambiguous(self):
        """Both ambiguous = True should pass."""
        class Ex:
            is_ambiguous = True
            missing_context = "The specific law being referenced"

        class Pred:
            is_ambiguous = True
            missing_context = "Which document is being referenced"

        assert ambiguity_detection_accuracy(Ex(), Pred()) is True

    def test_ambiguity_both_clear(self):
        """Both ambiguous = False should pass."""
        class Ex:
            is_ambiguous = False
            missing_context = "None"

        class Pred:
            is_ambiguous = False
            missing_context = "None"

        assert ambiguity_detection_accuracy(Ex(), Pred()) is True

    def test_ambiguity_mismatch(self):
        """Mismatch on ambiguous flag should fail."""
        class Ex:
            is_ambiguous = True
            missing_context = "Context"

        class Pred:
            is_ambiguous = False
            missing_context = "None"

        assert ambiguity_detection_accuracy(Ex(), Pred()) is False

    def test_string_ambiguous_flag_parsed(self):
        """String 'true'/'false' should be parsed correctly."""
        class Ex:
            is_ambiguous = "true"
            missing_context = "Context"

        class Pred:
            is_ambiguous = "true"
            missing_context = "Context here"

        assert ambiguity_detection_accuracy(Ex(), Pred()) is True


class TestReformulationMetrics:
    """Test reformulation evaluation metrics."""

    def test_complete_output_passes(self):
        """When both reformulated_query and reason are non-empty, quality passes."""
        import dspy

        example = dspy.Example(
            original_query="What are the requirements?",
            no_change_expected=False,
        )
        prediction = dspy.Example(
            reformulated_query="What are the requirements for the API endpoint?",
            reformulation_reason="Added API endpoint as context",
        )
        assert reformulation_quality(example, prediction) is True

    def test_empty_reformulated_query_fails(self):
        """Empty reformulated_query should fail quality check."""
        class Ex:
            original_query = "Test"
            no_change_expected = False

        class Pred:
            reformulated_query = ""
            reformulation_reason = "Some reason"

        assert reformulation_quality(Ex(), Pred()) is False

    def test_empty_reason_fails(self):
        """Empty reformulation_reason should fail quality check."""
        class Ex:
            original_query = "Test"
            no_change_expected = False

        class Pred:
            reformulated_query = "Test reformulated"
            reformulation_reason = ""

        assert reformulation_quality(Ex(), Pred()) is False

    def test_no_change_expected_matches_original(self):
        """When no_change_expected=True, reformulated should match original."""
        import dspy

        example = dspy.Example(
            original_query="What is Python?",
            no_change_expected=True,
        )
        prediction = dspy.Example(
            reformulated_query="What is Python?",
            reformulation_reason="No changes needed",
        )
        assert reformulation_quality(example, prediction) is True

    def test_length_sanity_pass(self):
        """Reasonable-length reformulation should pass sanity check."""
        class Ex:
            original_query = "What is Python?"

        class Pred:
            reformulated_query = "What is the Python programming language and its main features?"

        assert reformulation_length_sanity(Ex(), Pred()) is True

    def test_length_sanity_fail_excessive(self):
        """Excessively long reformulation should fail sanity check."""
        class Ex:
            original_query = "Hi"

        class Pred:
            reformulated_query = "Hello there my friend " * 50  # very long

        assert reformulation_length_sanity(Ex(), Pred()) is False

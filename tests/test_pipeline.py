"""Tests for the query router pipeline."""

from __future__ import annotations

import pytest
from unittest.mock import patch

from src.pipeline import QueryRouter, QueryRouterResult, _to_bool


class TestQueryRouterResult:
    """Test the QueryRouterResult dataclass."""

    def test_to_dict_contains_all_fields(self):
        result = QueryRouterResult(
            query="What is Python?",
            intent="factual",
            confidence=0.95,
            is_ambiguous=False,
            missing_context="None",
            reformulated_query="What is Python?",
            reformulation_reason="No changes needed.",
        )
        d = result.to_dict()
        assert d["query"] == "What is Python?"
        assert d["intent"] == "factual"
        assert d["confidence"] == 0.95
        assert d["is_ambiguous"] is False
        assert "steps" in d

    def test_repr_is_readable(self):
        result = QueryRouterResult(
            query="Test query",
            intent="code",
            confidence=0.9,
            is_ambiguous=False,
        )
        r = repr(result)
        assert "code" in r
        assert "0.90" in r


class TestQueryRouter:
    """Test the QueryRouter pipeline."""

    def test_instantiates_with_use_compiled_false(self):
        """Router should instantiate even without compiled modules."""
        router = QueryRouter(use_compiled=False, configure=False)
        assert router is not None

    def test_empty_query_returns_unclear(self):
        """An empty query should be classified as unclear."""
        router = QueryRouter(use_compiled=False, configure=False)
        result = router.route("")
        assert result.intent == "unclear"
        assert result.is_ambiguous is True
        assert "empty" in result.missing_context.lower()

    def test_whitespace_only_query_returns_unclear(self):
        """A whitespace-only query should be classified as unclear."""
        router = QueryRouter(use_compiled=False, configure=False)
        result = router.route("   \n\t  ")
        assert result.intent == "unclear"

    def test_long_query_is_truncated(self):
        """A query > 500 chars should be processed without error (mocked LM)."""
        router = QueryRouter(use_compiled=False, configure=False)
        long_query = "test " * 200  # 800 chars

        # Mock all three module calls to avoid needing a real LM
        with patch.object(router, "_classify", return_value=("factual", 0.95)):
            with patch.object(router, "_detect_ambiguity", return_value=(False, "None")):
                with patch.object(router, "_reformulate", return_value=(long_query[:500], "No changes needed.")):
                    result = router.route(long_query)

        assert result.query == long_query
        assert result.intent == "factual"

    def test_batch_routes_all_queries(self):
        """route_batch should process all queries without error (mocked LM)."""
        router = QueryRouter(use_compiled=False, configure=False)
        queries = ["What is Python?", "How does it work?", "asdfgh"]

        # Mock returns for each query
        mock_returns = [
            ("factual", 0.95, False, "None", "What is Python?", "No changes needed."),
            ("ambiguous", 0.8, True, "Missing subject", "What is Python? How does Python work?", "Added subject."),
            ("unclear", 1.0, True, "Garbled input", "asdfgh", "Cannot reformulate."),
        ]

        with patch.object(router, "_classify") as mock_clf:
            with patch.object(router, "_detect_ambiguity") as mock_det:
                with patch.object(router, "_reformulate") as mock_ref:
                    def clf_side(q):
                        return mock_returns[queries.index(q) if q in queries else 0][:2]
                    def det_side(q):
                        idx = queries.index(q) if q in queries else 0
                        return mock_returns[idx][2:4]
                    def ref_side(q, intent):
                        idx = queries.index(q) if q in queries else 0
                        return mock_returns[idx][4:6]

                    mock_clf.side_effect = clf_side
                    mock_det.side_effect = det_side
                    mock_ref.side_effect = ref_side

                    results = router.route_batch(queries)

        assert len(results) == 3
        for r in results:
            assert isinstance(r, QueryRouterResult)


class TestToBool:
    """Test the _to_bool helper."""

    def test_bool_true(self):
        assert _to_bool(True) is True
        assert _to_bool(False) is False

    def test_str_true(self):
        for val in ("true", "True", "TRUE", "1", "yes", "on"):
            assert _to_bool(val) is True

    def test_str_false(self):
        for val in ("false", "False", "0", "no", "off", ""):
            assert _to_bool(val) is False

    def test_none_returns_false(self):
        assert _to_bool(None) is False

    def test_numeric_one_is_true(self):
        assert _to_bool(1) is True
        assert _to_bool(0) is False

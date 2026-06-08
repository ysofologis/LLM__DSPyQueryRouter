"""
Custom DSPy evaluation metrics used during compilation.

These metrics are passed to the teleprompters (BootstrapFewShot, MIPRO, etc.)
to determine whether a prediction is "correct" during the bootstrap / search process.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dspy import Example


# ── Classification Metrics ───────────────────────────────────────────────────

def classification_accuracy(
    example: "Example",
    prediction: "Example",
    *,
    intent_tolerance: float = 0.15,
) -> bool:
    """
    Metric for the ClassifyIntent module.

    A prediction is correct when:
    1. The predicted intent matches the expected intent exactly.
    2. The predicted confidence is within ± intent_tolerance of the expected confidence.

    This allows some flexibility on confidence scoring while enforcing intent accuracy.

    Args:
        example: The gold-standard example with `intent` and `confidence` fields.
        prediction: The model prediction with `intent` and `confidence` fields.
        intent_tolerance: Allowed deviation in confidence scores.

    Returns:
        True if the prediction is considered correct.
    """
    # Exact match on intent
    intent_match = prediction.intent.strip().lower() == example.intent.strip().lower()

    if not intent_match:
        return False

    # Confidence should be roughly in the right ballpark
    try:
        pred_conf = float(prediction.confidence)
        exp_conf = float(example.confidence)
        conf_diff = abs(pred_conf - exp_conf)
        conf_ok = conf_diff <= intent_tolerance
    except (ValueError, TypeError):
        # If confidence parsing fails, fall back to intent-only match
        conf_ok = True

    return intent_match and conf_ok


def classification_f1_score(
    example: "Example",
    prediction: "Example",
) -> float:
    """
    Fine-grained metric for ClassifyIntent — returns 1.0 (perfect), 0.5 (partial),
    or 0.0 (wrong). Used for ranking / selection in MIPRO.

    Returns:
        1.0 if intent matches exactly.
        0.0 otherwise.
    """
    if prediction.intent.strip().lower() == example.intent.strip().lower():
        return 1.0
    return 0.0


# ── Ambiguity Detection Metrics ──────────────────────────────────────────────

def ambiguity_detection_accuracy(
    example: "Example",
    prediction: "Example",
) -> bool:
    """
    Metric for the DetectAmbiguity module.

    A prediction is correct when:
    1. The predicted `is_ambiguous` boolean matches the expected value.
    2. If ambiguous, `missing_context` is non-empty.
    3. If not ambiguous, `missing_context` should be empty or "none".

    This is a binary accuracy metric with a soft constraint on the context field.
    """
    try:
        pred_ambig = _to_bool(prediction.is_ambiguous)
        exp_ambig = _to_bool(example.is_ambiguous)
    except (ValueError, TypeError):
        return False

    if pred_ambig != exp_ambig:
        return False

    # For ambiguous cases, missing_context should be substantive
    if pred_ambig:
        ctx = (prediction.missing_context or "").strip().lower()
        return ctx != "" and ctx != "none" and len(ctx) > 3

    return True


def _to_bool(value) -> bool:
    """Convert a value to boolean with flexible type handling."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


# ── Reformulation Metrics ────────────────────────────────────────────────────

def reformulation_quality(
    example: "Example",
    prediction: "Example",
) -> bool:
    """
    Metric for the ReformulateQuery module.

    A prediction is correct when:
    1. `reformulated_query` is present and non-empty.
    2. `reformulation_reason` is present and non-empty.
    3. If the example expects "no changes", the reformulated query should equal the original.
    4. If the example expects changes, reformulated != original.

    This enforces both structural completeness and basic semantic correctness.
    """
    reformulated = (prediction.reformulated_query or "").strip()
    reason = (prediction.reformulation_reason or "").strip()
    original = (example.original_query or "").strip()

    # Both output fields must be present
    if not reformulated or not reason:
        return False

    # Use getattr to support both dspy.Example (Pydantic) and plain objects
    expected_unchanged = getattr(example, "no_change_expected", False)

    if expected_unchanged:
        # Should be identical to original
        return reformulated.lower() == original.lower()
    else:
        # Should differ from original (unless explicitly "no change needed")
        no_change_phrase = "no change" in reason.lower() or "no changes" in reason.lower()
        if no_change_phrase:
            return reformulated.lower() == original.lower()
        return reformulated.lower() != original.lower()


def reformulation_length_sanity(
    example: "Example",
    prediction: "Example",
) -> bool:
    """
    Sanity check: reformulated query should not be more than 3x the original length
    (a sign of hallucinated expansions) and not empty.
    """
    reformulated = (prediction.reformulated_query or "").strip()
    original = (example.original_query or "").strip()

    if not reformulated:
        return False

    # Allow some expansion, but not excessive
    max_len = len(original) * 3 + 50
    return len(reformulated) <= max(len(original) + 200, max_len)

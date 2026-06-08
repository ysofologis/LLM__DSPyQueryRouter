"""
DSPy Modules wrapping each signature.

Modules are thin wrappers around DSPy signatures that add module-level
configuration (e.g. ChainOfThought, chain-of-thought with verification, etc.)
and provide a clean interface for the pipeline.
"""

from __future__ import annotations

import dspy
from dspy import ChainOfThought, Module

from .signatures import ClassifyIntent, DetectAmbiguity, ReformulateQuery


class ClassifierModule(ChainOfThought):
    """
    Intent classifier using the ClassifyIntent signature.

    Uses ChainOfThought to elicit a brief reasoning step before outputting
    the classification, which tends to improve accuracy on ambiguous cases.

    Usage:
        classifier = ClassifierModule()
        result = classifier(query="What is the capital of France?")
        print(result.intent, result.confidence)
    """

    def __init__(self, *args, **kwargs):
        # ChainOfThought adds a reasoning step before the signature outputs
        super().__init__(ClassifyIntent, *args, **kwargs)


class DetectorModule(dspy.Predict):
    """
    Ambiguity detector using the DetectAmbiguity signature.

    Uses a standard Predict (no CoT) since the ambiguity decision is
    relatively straightforward and CoT can overthink edge cases.

    Usage:
        detector = DetectorModule()
        result = detector(query="What are the requirements?")
        print(result.is_ambiguous, result.missing_context)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(DetectAmbiguity, *args, **kwargs)


class ReformulatorModule(ChainOfThought):
    """
    Query reformulator using the ReformulateQuery signature.

    Uses ChainOfThought to reason about what makes a good reformulation
    before producing the output — particularly helpful for ambiguous queries.

    Usage:
        reformulator = ReformulatorModule()
        result = reformulator(
            original_query="What are the requirements?",
            intent="ambiguous",
        )
        print(result.reformulated_query, result.reformulation_reason)
    """

    def __init__(self, *args, **kwargs):
        super().__init__(ReformulateQuery, *args, **kwargs)

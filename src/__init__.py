"""
DSPy Query Router.

A DSPy-powered query intent classification and reformulation pipeline.
"""

from __future__ import annotations

from . import metrics
from . import modules as _modules
from . import signatures
from . import utils
from .modules import ClassifierModule, DetectorModule, ReformulatorModule
from .signatures import ClassifyIntent, DetectAmbiguity, ReformulateQuery
from .utils import (
    INTENT_CLASSES,
    VALID_INTENTS,
    Settings,
    configure_dspy,
    format_intent,
    format_reformulation_result,
    get_lm,
    get_settings,
    is_valid_intent,
    normalize_intent,
)

__all__ = [
    # Signatures
    "ClassifyIntent",
    "DetectAmbiguity",
    "ReformulateQuery",
    # Modules
    "ClassifierModule",
    "DetectorModule",
    "ReformulatorModule",
    # Utils
    "Settings",
    "configure_dspy",
    "get_lm",
    "get_settings",
    "format_intent",
    "format_reformulation_result",
    "is_valid_intent",
    "normalize_intent",
    "INTENT_CLASSES",
    "VALID_INTENTS",
    # Submodules
    "signatures",
    "modules",
    "utils",
    "metrics",
]

__version__ = "0.1.0"

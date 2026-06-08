"""
End-to-end Query Router pipeline.

Orchestrates: Classifier → Detector → Reformulator

Usage:
    from src.pipeline import QueryRouter

    router = QueryRouter()
    result = router.route("What are the requirements?")
    print(result.intent, result.confidence)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal, Optional

# ── Project root on path ──────────────────────────────────────────────────────
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import dspy

from src.compile import load_compiled
from src.modules import ClassifierModule, DetectorModule, ReformulatorModule
from src.utils import (
    configure_dspy,
    get_settings,
    is_valid_intent,
    normalize_intent,
)

# ── Result dataclass ───────────────────────────────────────────────────────────

class QueryRouterResult:
    """
    Structured result from the QueryRouter pipeline.

    Attributes:
        query (str): The original user query.
        intent (str): Classified intent.
        confidence (float): Confidence score (0.0–1.0).
        is_ambiguous (bool): Whether the query is ambiguous.
        missing_context (str): If ambiguous, what's missing.
        reformulated_query (str): The (possibly) reformulated query.
        reformulation_reason (str): Why the reformulation did or didn't change.
        all_steps (list[dict]): Full trace of each step's inputs/outputs.
    """

    def __init__(
        self,
        query: str,
        *,
        intent: str = "",
        confidence: float = 0.0,
        is_ambiguous: bool = False,
        missing_context: str = "",
        reformulated_query: str = "",
        reformulation_reason: str = "",
        all_steps: Optional[list[dict[str, Any]]] = None,
    ):
        self.query = query
        self.intent = intent
        self.confidence = confidence
        self.is_ambiguous = is_ambiguous
        self.missing_context = missing_context
        self.reformulated_query = reformulated_query
        self.reformulation_reason = reformulation_reason
        self.all_steps: list[dict[str, Any]] = all_steps or []

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "intent": self.intent,
            "confidence": self.confidence,
            "is_ambiguous": self.is_ambiguous,
            "missing_context": self.missing_context,
            "reformulated_query": self.reformulated_query,
            "reformulation_reason": self.reformulation_reason,
            "steps": self.all_steps,
        }

    def __repr__(self) -> str:
        return (
            f"QueryRouterResult(intent={self.intent!r}, confidence={self.confidence:.2f}, "
            f"is_ambiguous={self.is_ambiguous}, reformulated={self.reformulated_query!r})"
        )


# ── Pipeline ─────────────────────────────────────────────────────────────────

class QueryRouter:
    """
    End-to-end query understanding pipeline.

    Stages:
        1. Classify intent (factual, opinion, code, creative, ambiguous, off_topic, unclear)
        2. Detect ambiguity (is_ambiguous + missing_context)
        3. Reformulate (if ambiguous or off_topic)

    Args:
        compiled_dir: Path to compiled DSPy module files. If None, uses compiled/.
        use_compiled: If True, load compiled modules. If False, use zero-shot (uncompiled).
        configure: If True, configure DSPy settings on init.
    """

    def __init__(
        self,
        *,
        compiled_dir: Optional[Path] = None,
        use_compiled: bool = True,
        configure: bool = True,
    ):
        self.compiled_dir = compiled_dir or (Path(__file__).parent.parent / "compiled")

        if configure:
            settings = get_settings()
            configure_dspy(tracing=settings.tracing.enabled)

        self._classifier: Optional[ClassifierModule] = None
        self._detector: Optional[DetectorModule] = None
        self._reformulator: Optional[ReformulatorModule] = None
        self._use_compiled = use_compiled
        self._loaded = False

    def _ensure_loaded(self) -> None:
        """Lazy-load compiled modules on first use."""
        if self._loaded:
            return

        if self._use_compiled and self.compiled_dir.exists():
            try:
                self._classifier = load_compiled("classifier", dir=self.compiled_dir)
                self._detector = load_compiled("detector", dir=self.compiled_dir)
                self._reformulator = load_compiled("reformulator", dir=self.compiled_dir)
                print("[QueryRouter] Loaded compiled modules")
            except FileNotFoundError as e:
                print(f"[QueryRouter] Warning: {e}. Falling back to zero-shot modules.")
                self._use_compiled = False

        if not self._use_compiled:
            self._classifier = ClassifierModule()
            self._detector = DetectorModule()
            self._reformulator = ReformulatorModule()
            print("[QueryRouter] Using zero-shot (uncompiled) modules")

        self._loaded = True

    def _classify(self, query: str) -> tuple[str, float]:
        """Run the classifier and return (intent, confidence)."""
        self._ensure_loaded()
        result = self._classifier(query=query)  # type: ignore[union-attr]
        intent = normalize_intent(result.intent or "")
        if not is_valid_intent(intent):
            intent = "unclear"
        try:
            confidence = float(result.confidence or 0.5)
        except (ValueError, TypeError):
            confidence = 0.5
        return intent, confidence

    def _detect_ambiguity(self, query: str) -> tuple[bool, str]:
        """Run the ambiguity detector and return (is_ambiguous, missing_context)."""
        self._ensure_loaded()
        result = self._detector(query=query)  # type: ignore[union-attr]
        is_ambig = _to_bool(result.is_ambiguous)
        ctx = (result.missing_context or "None").strip()
        return is_ambig, ctx

    def _reformulate(self, original_query: str, intent: str) -> tuple[str, str]:
        """Run the reformulator and return (reformulated_query, reason)."""
        self._ensure_loaded()
        result = self._reformulator(  # type: ignore[union-attr]
            original_query=original_query,
            intent=intent,
        )
        reformulated = (result.reformulated_query or original_query).strip()
        reason = (result.reformulation_reason or "No reason provided").strip()
        return reformulated, reason

    def route(self, query: str) -> QueryRouterResult:
        """
        Process a user query through the full pipeline.

        Args:
            query: The raw user query.

        Returns:
            QueryRouterResult with all pipeline outputs.
        """
        # Edge case: empty or whitespace query
        if not query or not query.strip():
            return QueryRouterResult(
                query=query,
                intent="unclear",
                confidence=1.0,
                is_ambiguous=True,
                missing_context="Empty query — no input provided.",
                reformulated_query="",
                reformulation_reason="Cannot reformulate: empty query.",
                all_steps=[{"stage": "empty_check", "result": "empty"}],
            )

        # Truncate very long queries
        original_query = query.strip()
        if len(original_query) > 500:
            original_query = original_query[:500]

        steps: list[dict[str, Any]] = []

        # Stage 1: Classification
        intent, confidence = self._classify(original_query)
        steps.append({
            "stage": "classify",
            "input": original_query,
            "output": {"intent": intent, "confidence": confidence},
        })

        # Stage 2: Ambiguity Detection
        is_ambiguous, missing_context = self._detect_ambiguity(original_query)
        steps.append({
            "stage": "detect_ambiguity",
            "input": original_query,
            "output": {"is_ambiguous": is_ambiguous, "missing_context": missing_context},
        })

        # Stage 3: Reformulation
        reformulated, reason = self._reformulate(original_query, intent)
        steps.append({
            "stage": "reformulate",
            "input": {"original_query": original_query, "intent": intent},
            "output": {"reformulated_query": reformulated, "reason": reason},
        })

        return QueryRouterResult(
            query=query,
            intent=intent,
            confidence=confidence,
            is_ambiguous=is_ambiguous,
            missing_context=missing_context,
            reformulated_query=reformulated,
            reformulation_reason=reason,
            all_steps=steps,
        )

    def route_batch(self, queries: list[str]) -> list[QueryRouterResult]:
        """Process multiple queries sequentially."""
        return [self.route(q) for q in queries]


# ── Helper ────────────────────────────────────────────────────────────────────

def _to_bool(value) -> bool:
    """Convert a value to boolean with flexible type handling."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on", "ambiguous")
    return bool(value)


# ── CLI Entry Point ────────────────────────────────────────────────────────────

def main() -> None:
    """Simple CLI for testing the pipeline."""
    import argparse

    parser = argparse.ArgumentParser(description="Test the Query Router pipeline")
    parser.add_argument("query", nargs="?", help="Query to route")
    parser.add_argument("--file", "-f", type=Path, help="File with queries (one per line)")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    router = QueryRouter(use_compiled=False)  # start with zero-shot for testing

    queries: list[str] = []
    if args.file:
        queries = [line.strip() for line in args.file if line.strip()]
    elif args.query:
        queries = [args.query]
    else:
        # Interactive mode
        print("DSPy Query Router — Interactive Mode (Ctrl+C to exit)")
        print()
        while True:
            try:
                q = input("Query> ").strip()
                if not q:
                    continue
                result = router.route(q)
                if args.json:
                    import json
                    print(json.dumps(result.to_dict(), indent=2))
                else:
                    print(f"  Intent: {result.intent} ({result.confidence:.0%})")
                    print(f"  Ambiguous: {result.is_ambiguous}")
                    if result.is_ambiguous:
                        print(f"  Missing: {result.missing_context}")
                    print(f"  Reformulated: {result.reformulated_query}")
                    print(f"  Reason: {result.reformulation_reason}")
                print()
            except (KeyboardInterrupt, EOFError):
                break

    for q in queries:
        result = router.route(q)
        if args.json:
            import json
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(f"Query: {q}")
            print(f"  → Intent: {result.intent} ({result.confidence:.0%})")
            print(f"    Ambiguous: {result.is_ambiguous}")
            if result.is_ambiguous:
                print(f"    Missing context: {result.missing_context}")
            print(f"    Reformulated: {result.reformulated_query}")
            print(f"    Reason: {result.reformulation_reason}")
            print()


if __name__ == "__main__":
    main()

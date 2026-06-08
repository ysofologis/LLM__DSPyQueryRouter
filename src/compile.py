"""
Compilation scripts for DSPy modules.

Each module uses an appropriate teleprompter:
  - ClassifierModule  → BootstrapFewShot
  - DetectorModule     → BootstrapFewShot
  - ReformulatorModule → MIPRO (multi-trial search)

Usage:
    python -m src.compile
    python -m src.compile --module classifier
    python -m src.compile --module all --trials 30
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import dspy

from src import configure_dspy, get_lm, get_settings
from src.metrics import (
    ambiguity_detection_accuracy,
    classification_accuracy,
    reformulation_length_sanity,
    reformulation_quality,
)
from src.modules import ClassifierModule, DetectorModule, ReformulatorModule

# ── Paths ─────────────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).parent.parent
_COMPILED_DIR = _PROJECT_ROOT / "compiled"


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    """Load examples from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def examples_from_dicts(
    records: list[dict],
    *,
    classification: bool = True,
) -> list[dspy.Example]:
    """
    Convert a list of dicts to a list of dspy.Example objects.

    Args:
        records: List of record dicts from JSONL.
        classification: If True, load as classification examples.
                       If False, load as reformulation examples.
    """
    examples = []
    for record in records:
        if classification:
            ex = dspy.Example(
                query=record["query"],
                intent=record["intent"],
                confidence=record["confidence"],
                is_ambiguous=record["is_ambiguous"],
                missing_context=record.get("missing_context", "None"),
            ).with_inputs("query")
        else:
            ex = dspy.Example(
                original_query=record["original_query"],
                intent=record["intent"],
                reformulated_query=record["reformulated_query"],
                reformulation_reason=record["reformulation_reason"],
                no_change_expected=record.get("no_change_expected", False),
            ).with_inputs("original_query", "intent")
        examples.append(ex)
    return examples


# ── Compilation Functions ───────────────────────────────────────────────────────

def compile_classifier(
    *,
    trainset: list[dspy.Example] | None = None,
    max_bootstrapped_demos: int = 8,
    max_labeled_demos: int = 16,
) -> ClassifierModule:
    """
    Compile the ClassifierModule using BootstrapFewShot.

    Args:
        trainset: Training examples. If None, loaded from intent_train.jsonl.
        max_bootstrapped_demos: Max bootstrapped (positive) examples per fold.
        max_labeled_demos: Max labeled examples shown per fold.

    Returns:
        The compiled ClassifierModule.
    """
    from dspy.teleprompt import BootstrapFewShot

    if trainset is None:
        settings = get_settings()
        data_path = _PROJECT_ROOT / "data" / "intent_train.jsonl"
        records = load_jsonl(data_path)
        trainset = examples_from_dicts(records, classification=True)

    # Metric: exact intent match + confidence tolerance
    metric = lambda ex, pred, _: classification_accuracy(ex, pred)

    teleprompter = BootstrapFewShot(
        metric=metric,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
    )

    compiler_lm = get_lm(model="gpt-4o-mini", temperature=0.0)
    with dspy.settings.context(lm=compiler_lm):
        classifier = ClassifierModule()
        compiled = teleprompter.compile(classifier, trainset=trainset)
        print(f"[compile_classifier] BootstrapFewShot compiled {len(trainset)} examples")
        return compiled


def compile_detector(
    *,
    trainset: list[dspy.Example] | None = None,
    max_bootstrapped_demos: int = 8,
    max_labeled_demos: int = 16,
) -> DetectorModule:
    """
    Compile the DetectorModule using BootstrapFewShot.

    Args:
        trainset: Training examples. If None, loaded from intent_train.jsonl.
        max_bootstrapped_demos: Max bootstrapped examples per fold.
        max_labeled_demos: Max labeled examples shown per fold.

    Returns:
        The compiled DetectorModule.
    """
    from dspy.teleprompt import BootstrapFewShot

    if trainset is None:
        settings = get_settings()
        data_path = _PROJECT_ROOT / "data" / "intent_train.jsonl"
        records = load_jsonl(data_path)
        trainset = examples_from_dicts(records, classification=True)

    # Metric: exact ambiguity boolean match + missing_context presence
    metric = lambda ex, pred, _: ambiguity_detection_accuracy(ex, pred)

    teleprompter = BootstrapFewShot(
        metric=metric,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos,
    )

    compiler_lm = get_lm(model="gpt-4o-mini", temperature=0.0)
    with dspy.settings.context(lm=compiler_lm):
        detector = DetectorModule()
        compiled = teleprompter.compile(detector, trainset=trainset)
        print(f"[compile_detector] BootstrapFewShot compiled {len(trainset)} examples")
        return compiled


def compile_reformulator(
    *,
    trainset: list[dspy.Example] | None = None,
    num_trials: int = 30,
    max_bootstrapped_demos: int = 4,
) -> ReformulatorModule:
    """
    Compile the ReformulatorModule using MIPRO.

    MIPRO searches over instruction / prefix / description combinations
    to find the best prompt for the complex multi-output reformulation task.

    Args:
        trainset: Reformulation examples. If None, loaded from reformulation_train.jsonl.
        num_trials: Number of MIPRO trials (search budget).
        max_bootstrapped_demos: Max demos per trial.

    Returns:
        The compiled ReformulatorModule.
    """
    from dspy.teleprompt import MIPRO

    if trainset is None:
        settings = get_settings()
        data_path = _PROJECT_ROOT / "data" / "reformulation_train.jsonl"
        records = load_jsonl(data_path)
        trainset = examples_from_dicts(records, classification=False)

    # Combined metric: quality + length sanity
    def metric(ex, pred, _):
        return reformulation_quality(ex, pred) and reformulation_length_sanity(ex, pred)

    teleprompter = MIPRO(
        metric=metric,
        num_trials=num_trials,
        max_bootstrapped_demos=max_bootstrapped_demos,
        verbose=True,
    )

    compiler_lm = get_lm(model="gpt-4o-mini", temperature=0.0)
    with dspy.settings.context(lm=compiler_lm):
        reformulator = ReformulatorModule()
        compiled = teleprompter.compile(reformulator, trainset=trainset)
        print(f"[compile_reformulator] MIPRO completed {num_trials} trials on {len(trainset)} examples")
        return compiled


# ── Save / Load Compiled Modules ───────────────────────────────────────────────

def save_compiled(
    module: dspy.Module,
    name: str,
    *,
    dir: Path | None = None,
) -> Path:
    """
    Save a compiled DSPy module to disk.

    Uses dspy.save / dspy.load under the hood.
    """
    dir = dir or _COMPILED_DIR
    dir.mkdir(parents=True, exist_ok=True)
    path = dir / f"{name}.json"
    dspy.save(path=str(path), **module.state())
    print(f"[save] Saved compiled module → {path}")
    return path


def load_compiled(name: str, *, dir: Path | None = None) -> dspy.Module:
    """Load a compiled DSPy module from disk."""
    dir = dir or _COMPILED_DIR
    path = dir / f"{name}.json"
    state = dspy.load(str(path))
    print(f"[load] Loaded compiled module ← {path}")
    return state


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Compile DSPy Query Router modules")
    parser.add_argument(
        "--module", "-m",
        choices=["classifier", "detector", "reformulator", "all"],
        default="all",
        help="Which module(s) to compile",
    )
    parser.add_argument(
        "--trials", "-t",
        type=int,
        default=30,
        help="Number of MIPRO trials for reformulator",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip compilation if a compiled file already exists",
    )
    args = parser.parse_args()

    _COMPILED_DIR.mkdir(parents=True, exist_ok=True)

    # Configure DSPy
    configure_dspy(tracing=get_settings().tracing.enabled)
    print(f"Compiling with DSPy...")

    compiled: dict[str, dspy.Module] = {}

    if args.module in ("classifier", "all"):
        clf_path = _COMPILED_DIR / "classifier.json"
        if args.skip_existing and clf_path.exists():
            print("[skip] classifier already compiled")
        else:
            compiled["classifier"] = compile_classifier()
            save_compiled(compiled["classifier"], "classifier")

    if args.module in ("detector", "all"):
        det_path = _COMPILED_DIR / "detector.json"
        if args.skip_existing and det_path.exists():
            print("[skip] detector already compiled")
        else:
            compiled["detector"] = compile_detector()
            save_compiled(compiled["detector"], "detector")

    if args.module in ("reformulator", "all"):
        ref_path = _COMPILED_DIR / "reformulator.json"
        if args.skip_existing and ref_path.exists():
            print("[skip] reformulator already compiled")
        else:
            compiled["reformulator"] = compile_reformulator(num_trials=args.trials)
            save_compiled(compiled["reformulator"], "reformulator")

    print(f"\n✅ Compilation complete. {len(compiled)} module(s) saved to {_COMPILED_DIR}/")


if __name__ == "__main__":
    main()

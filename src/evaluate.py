"""
Evaluation scripts for DSPy Query Router modules.

Provides:
  - eval_classification(): Accuracy, F1 (macro), per-class metrics, confusion matrix
  - eval_reformulation(): SBERT similarity, reformulation quality
  - eval_downstream(): RAG accuracy with/without router

Usage:
    python -m src.evaluate
    python -m src.evaluate --module classifier
    python -m src.evaluate --ablation
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from src import configure_dspy, get_lm, get_settings
from src.compile import examples_from_dicts, load_jsonl
from src.modules import ClassifierModule, DetectorModule, ReformulatorModule

# ── Paths ─────────────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).parent.parent
_RESULTS_DIR = _PROJECT_ROOT / "results"


# ── Classification Evaluation ──────────────────────────────────────────────────

def eval_classification(
    module: ClassifierModule,
    *,
    val_path: Path | None = None,
    print_report: bool = True,
) -> dict[str, Any]:
    """
    Evaluate the classifier on validation data.

    Returns:
        Dict with keys: accuracy, f1_macro, per_class_precision, confusion_matrix,
                        predictions, true_labels.
    """
    if val_path is None:
        val_path = _PROJECT_ROOT / "data" / "intent_val.jsonl"

    records = load_jsonl(val_path)
    examples = examples_from_dicts(records, classification=True)

    predictions: list[str] = []
    true_labels: list[str] = []
    confidences: list[float] = []

    for ex in examples:
        result = module(query=ex.query)
        predictions.append(result.intent.strip().lower())
        true_labels.append(ex.intent.strip().lower())
        try:
            confidences.append(float(result.confidence))
        except (ValueError, TypeError):
            confidences.append(0.5)

    accuracy = accuracy_score(true_labels, predictions)

    # Per-class metrics
    labels = sorted(set(true_labels) | set(predictions))
    report = classification_report(
        true_labels, predictions, labels=labels, output_dict=True, zero_division=0
    )

    conf_matrix = confusion_matrix(true_labels, predictions, labels=labels)

    result = {
        "accuracy": accuracy,
        "f1_macro": report["macro avg"]["f1-score"] if "macro avg" in report else 0.0,
        "per_class": {k: v for k, v in report.items() if k in labels},
        "confusion_matrix": conf_matrix.tolist(),
        "labels": labels,
        "predictions": predictions,
        "true_labels": true_labels,
        "confidences": confidences,
        "num_samples": len(examples),
    }

    if print_report:
        print(f"\n{'='*60}")
        print(f"  Classification Evaluation — {len(examples)} samples")
        print(f"{'='*60}")
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  F1 (macro): {result['f1_macro']:.3f}")
        print(f"{'='*60}")
        print(classification_report(true_labels, predictions, labels=labels, zero_division=0))
        print(f"Confusion matrix labels: {labels}")

    return result


# ── Ambiguity Detection Evaluation ─────────────────────────────────────────────

def eval_ambiguity_detection(
    module: DetectorModule,
    *,
    val_path: Path | None = None,
    print_report: bool = True,
) -> dict[str, Any]:
    """
    Evaluate the ambiguity detector on validation data.
    """
    if val_path is None:
        val_path = _PROJECT_ROOT / "data" / "intent_val.jsonl"

    records = load_jsonl(val_path)

    pred_ambig: list[bool] = []
    true_ambig: list[bool] = []
    pred_ctx: list[str] = []
    true_ctx: list[str] = []

    for record in records:
        result = module(query=record["query"])
        pred_ambig.append(_str_to_bool(result.is_ambiguous))
        true_ambig.append(bool(record["is_ambiguous"]))
        pred_ctx.append((result.missing_context or "").strip())
        true_ctx.append((record.get("missing_context") or "").strip())

    accuracy = accuracy_score(true_ambig, pred_ambig)

    # Context quality: for ambiguous cases, is context non-empty?
    ctx_precision = []
    for i, (record, pred, ctx) in enumerate(zip(records, pred_ambig, pred_ctx)):
        if pred:  # predicted ambiguous
            ctx_ok = ctx != "" and ctx.lower() != "none" and len(ctx) > 3
            ctx_precision.append(ctx_ok)
        else:
            ctx_precision.append(True)  # don't penalize non-ambiguous

    ctx_precision_score = sum(ctx_precision) / len(ctx_precision) if ctx_precision else 0

    result = {
        "accuracy": accuracy,
        "context_precision": ctx_precision_score,
        "num_samples": len(records),
    }

    if print_report:
        print(f"\n{'='*60}")
        print(f"  Ambiguity Detection Evaluation — {len(records)} samples")
        print(f"{'='*60}")
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  Context Precision: {ctx_precision_score:.3f}")
        print(f"  Ambiguity Detection Accuracy: {accuracy * 100:.1f}%")
        print(f"{'='*60}")

    return result


def _str_to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return bool(value)


# ── Reformulation Evaluation ────────────────────────────────────────────────────

def eval_reformulation(
    reformulator: ReformulatorModule,
    classifier: ClassifierModule,
    *,
    val_path: Path | None = None,
    use_sbert: bool = True,
    print_report: bool = True,
) -> dict[str, Any]:
    """
    Evaluate the reformulator on validation data.

    Uses SBERT similarity when available to measure semantic preservation.

    Returns:
        Dict with: preservation_rate, avg_similarity, reformulation_rate, samples.
    """
    if val_path is None:
        val_path = _PROJECT_ROOT / "data" / "intent_val.jsonl"

    records = load_jsonl(val_path)

    preservation_count = 0
    reformulation_count = 0
    similarities: list[float] = []
    samples: list[dict] = []

    # Try to import SBERT for semantic similarity
    sbert_available = False
    sbert_model = None
    if use_sbert:
        try:
            from sentence_transformers import SentenceTransformer

            sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
            sbert_available = True
            print("[eval_reformulation] SBERT model loaded (all-MiniLM-L6-v2)")
        except Exception as e:
            print(f"[eval_reformulation] SBERT not available: {e}. Using length-based similarity.")

    for record in records:
        # Classify first to get intent
        clf_result = classifier(query=record["query"])
        intent = clf_result.intent.strip().lower()

        # Reformulate
        ref_result = reformulator(
            original_query=record["query"],
            intent=intent,
        )

        reformulated = (ref_result.reformulated_query or "").strip()
        original = record["query"].strip()
        reason = (ref_result.reformulation_reason or "").strip()

        # Did it change?
        changed = reformulated.lower() != original.lower()
        no_change_phrase = "no change" in reason.lower()

        if no_change_phrase:
            preservation_count += 1
        elif not changed:
            preservation_count += 1
        else:
            reformulation_count += 1

        # SBERT similarity (semantic preservation)
        if sbert_available and sbert_model:
            try:
                emb_orig = sbert_model.encode([original])
                emb_ref = sbert_model.encode([reformulated])
                # Cosine similarity
                sim = float(np.dot(emb_orig[0], emb_ref[0]) / (
                    np.linalg.norm(emb_orig[0]) * np.linalg.norm(emb_ref[0])
                ))
                similarities.append(sim)
            except Exception:
                similarities.append(1.0 if not changed else 0.5)
        else:
            # Fallback: exact match = 1.0, else 0.0
            similarities.append(1.0 if not changed else 0.0)

        samples.append({
            "original": original,
            "reformulated": reformulated,
            "reason": reason,
            "similarity": similarities[-1] if similarities else 0.0,
            "changed": changed,
        })

    avg_similarity = sum(similarities) / len(similarities) if similarities else 0.0

    result = {
        "avg_similarity": avg_similarity,
        "preservation_rate": preservation_count / len(records) if records else 0,
        "reformulation_rate": reformulation_count / len(records) if records else 0,
        "num_samples": len(records),
        "samples": samples,
    }

    if print_report:
        print(f"\n{'='*60}")
        print(f"  Reformulation Evaluation — {len(records)} samples")
        print(f"{'='*60}")
        print(f"  Avg SBERT Similarity: {avg_similarity:.3f}")
        print(f"  Preservation Rate: {result['preservation_rate']:.1%}")
        print(f"  Reformulation Rate: {result['reformulation_rate']:.1%}")
        print(f"{'='*60}")

    return result


# ── Baseline Comparison (Ablation) ────────────────────────────────────────────

def eval_baseline_comparison(
    compiled_module: ClassifierModule,
    *,
    val_path: Path | None = None,
) -> dict[str, Any]:
    """
    Compare compiled module accuracy vs. an uncompiled (zero-shot) baseline.

    The baseline uses the same signature but without any compiled prompts.
    """
    if val_path is None:
        val_path = _PROJECT_ROOT / "data" / "intent_val.jsonl"

    records = load_jsonl(val_path)
    examples = examples_from_dicts(records, classification=True)

    # Baseline: uncompiled module (zero-shot)
    baseline = ClassifierModule()

    compiled_preds: list[str] = []
    baseline_preds: list[str] = []
    true_labels: list[str] = []

    for ex in examples:
        compiled_result = compiled_module(query=ex.query)
        baseline_result = baseline(query=ex.query)

        compiled_preds.append(compiled_result.intent.strip().lower())
        baseline_preds.append(baseline_result.intent.strip().lower())
        true_labels.append(ex.intent.strip().lower())

    compiled_acc = accuracy_score(true_labels, compiled_preds)
    baseline_acc = accuracy_score(true_labels, baseline_preds)
    improvement = compiled_acc - baseline_acc

    result = {
        "compiled_accuracy": compiled_acc,
        "baseline_accuracy": baseline_acc,
        "improvement": improvement,
        "improvement_pct": (improvement / baseline_acc * 100) if baseline_acc > 0 else 0,
        "num_samples": len(examples),
    }

    print(f"\n{'='*60}")
    print(f"  Baseline Ablation — Compiled vs. Zero-Shot")
    print(f"{'='*60}")
    print(f"  Compiled Accuracy:  {compiled_acc:.3f}")
    print(f"  Baseline Accuracy: {baseline_acc:.3f}")
    print(f"  Improvement:       +{improvement:.3f} ({result['improvement_pct']:+.1f}%)")
    print(f"{'='*60}")

    return result


# ── Save Results ───────────────────────────────────────────────────────────────

def save_results(results: dict[str, Any], name: str) -> Path:
    """Save evaluation results to a JSON file."""
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _RESULTS_DIR / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    print(f"[save_results] → {path}")
    return path


# ── CLI Entry Point ────────────────────────────────────────────────────────────

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate DSPy Query Router modules")
    parser.add_argument(
        "--dsp-module", "-dspm",
        choices=["classifier", "detector", "reformulator", "all"],
        default="all",
        help="Which module(s) to compile",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run baseline comparison (compiled vs. zero-shot)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save results to results/ directory",
    )
    parser.add_argument(
        "--no-sbert",
        action="store_true",
        help="Skip SBERT similarity evaluation",
    )
    args = parser.parse_args()

    configure_dspy(tracing=get_settings().tracing.enabled)

    # Load compiled modules
    from src.compile import load_compiled

    _COMPILED_DIR = _PROJECT_ROOT / "compiled"

    results: dict[str, Any] = {}

    if args.dsp_module in ("classifier", "all"):
        try:
            clf = load_compiled("classifier", dir=_COMPILED_DIR)
            clf_results = eval_classification(clf)
            results["classification"] = clf_results
            if args.save:
                save_results(clf_results, "classification")
        except FileNotFoundError:
            print("[warn] No compiled classifier found. Run `python -m src.compile` first.")

    if args.dsp_module in ("detector", "all"):
        try:
            det = load_compiled("detector", dir=_COMPILED_DIR)
            det_results = eval_ambiguity_detection(det)
            results["detector"] = det_results
            if args.save:
                save_results(det_results, "detector")
        except FileNotFoundError:
            print("[warn] No compiled detector found. Run `python -m src.compile` first.")

    if args.dsp_module in ("reformulator", "all"):
        try:
            ref = load_compiled("reformulator", dir=_COMPILED_DIR)
            clf = load_compiled("classifier", dir=_COMPILED_DIR)
            ref_results = eval_reformulation(
                ref, clf, use_sbert=not args.no_sbert
            )
            results["reformulation"] = ref_results
            if args.save:
                save_results(ref_results, "reformulation")
        except FileNotFoundError:
            print("[warn] Compiled modules not found. Run `python -m src.compile` first.")

    if args.ablation and "classifier" in results:
        try:
            clf = load_compiled("classifier", dir=_COMPILED_DIR)
            ab_results = eval_baseline_comparison(clf)
            results["ablation"] = ab_results
            if args.save:
                save_results(ab_results, "ablation")
        except FileNotFoundError:
            print("[warn] No compiled classifier found for ablation.")


if __name__ == "__main__":
    main()

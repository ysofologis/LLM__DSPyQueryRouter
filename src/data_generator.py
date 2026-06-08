"""
LLM-based synthetic data generator.

Uses an LLM to generate additional training examples for each intent class,
expanding the hand-labeled seed data by a configurable factor.

This is useful because DSPy's few-shot compilation benefits from having
a diverse set of examples per class, but hand-labeling 100+ examples
per class is tedious. We hand-label ~30 and augment 5-10x with LLM-generated
variations.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Generator, Optional

from src.utils import get_lm


# ── Prompt Templates ───────────────────────────────────────────────────────────

_AUGMENT_PROMPT = """\
You are a data augmentation assistant. Generate {count} diverse variations of the
following query that fit the intent class "{intent_class}".

**Intent description:** {intent_description}

**Original query:**
{query}

**Requirements:**
1. Each variation should be semantically similar but phrased differently.
2. Vary the sentence structure, vocabulary, and tone.
3. Include some edge-case variations (very short, very long, different punctuation).
4. Return ONLY valid JSON — a list of objects with a "query" field.
5. Do not include any explanation or preamble.

**Output format:**
[
  {{"query": "variation 1"}},
  {{"query": "variation 2"}},
  ...
]
"""


_REFORMULATION_PROMPT = """\
You are a data augmentation assistant. Generate {count} examples of query reformulation
pairs for the intent class "{intent_class}".

**Intent description:** {intent_description}

For each example, provide:
- "original_query": A naturally ambiguous or vague query
- "reformulated_query": A clear, rewritten version
- "reformulation_reason": A brief explanation of what changed
- "no_change_expected": true if the reformulation should return the original unchanged

**Output format (JSON list):**
[
  {{
    "original_query": "...",
    "reformulated_query": "...",
    "reformulation_reason": "...",
    "no_change_expected": false
  }},
  ...
]
"""


# ── Intent Descriptions ──────────────────────────────────────────────────────

INTENT_DESCRIPTIONS: dict[str, str] = {
    "factual": "Seek factual information, knowledge retrieval, or specific answers",
    "opinion": "Seek opinions, perspectives, advice, or open-ended discussion",
    "code": "Programming or technical request (write, debug, explain code)",
    "creative": "Generate creative content (stories, poems, art descriptions)",
    "ambiguous": "Query lacks specificity — missing subject, context, or scope",
    "off_topic": "Out of scope for the system's domain (e.g. weather, sports, personal topics)",
    "unclear": "Garbled input, gibberish, too short to parse, or meaningless",
}


# ── Generator Class ──────────────────────────────────────────────────────────

class DataGenerator:
    """
    Generate synthetic training examples using an LLM.

    Args:
        model: LLM model to use for generation.
        count_per_example: How many variations to generate per seed example.
        temperature: Sampling temperature for generation.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        count_per_example: int = 5,
        temperature: float = 0.8,
    ):
        self.model = model or "gpt-4o-mini"
        self.count_per_example = count_per_example
        self.temperature = temperature

    def _generate_variations(
        self,
        query: str,
        intent_class: str,
        intent_description: str,
        no_change_expected: bool = False,
    ) -> list[dict[str, Any]]:
        """Generate variations for a single seed example."""
        lm = get_lm(model=self.model, temperature=self.temperature)

        if no_change_expected:
            prompt = _AUGMENT_PROMPT.format(
                count=self.count_per_example,
                intent_class=intent_class,
                intent_description=intent_description,
                query=query,
            )
        else:
            prompt = _REFORMULATION_PROMPT.format(
                count=self.count_per_example,
                intent_class=intent_class,
                intent_description=intent_description,
            )

        response = lm(prompt, **lm.kwargs)  # type: ignore[attr-defined]
        content = response[0] if isinstance(response, list) else response

        if isinstance(content, dict):
            text = content.get("content", "")
        elif isinstance(content, str):
            text = content
        else:
            text = str(content)

        # Parse JSON from the response
        try:
            # Try to extract JSON array from markdown code blocks
            text = text.strip()
            if text.startswith("```"):
                # Strip markdown code fences
                lines = text.split("\n")
                text = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
            variations = json.loads(text)
        except (json.JSONDecodeError, Exception):
            print(f"Warning: Failed to parse LLM response: {text[:200]}")
            return []

        if not isinstance(variations, list):
            return []

        return variations

    def augment_intent_data(
        self,
        seed_examples: list[dict[str, Any]],
        intent_class: str,
    ) -> Generator[dict[str, Any], None, None]:
        """
        Generate augmented variations from seed examples for a single intent class.

        Args:
            seed_examples: List of dicts with at least a "query" field.
            intent_class: The intent class label.

        Yields:
            Augmented example dicts with all required fields.
        """
        intent_description = INTENT_DESCRIPTIONS.get(intent_class, "")

        for example in seed_examples:
            query = example.get("query", "")
            no_change = example.get("no_change_expected", False)

            variations = self._generate_variations(
                query=query,
                intent_class=intent_class,
                intent_description=intent_description,
                no_change_expected=no_change,
            )

            for variation in variations:
                aug = {
                    "intent": intent_class,
                    "confidence": example.get("confidence", 0.9),
                    "is_ambiguous": example.get("is_ambiguous", False),
                    "missing_context": example.get("missing_context", "None"),
                    "no_change_expected": example.get("no_change_expected", False),
                    "original_query": variation.get("query") or variation.get("original_query", ""),
                    "reformulated_query": variation.get("reformulated_query", ""),
                    "reformulation_reason": variation.get("reformulation_reason", ""),
                    "augmented": True,
                }
                yield aug

    def augment_all(
        self,
        seed_data: dict[str, list[dict[str, Any]]],
        output_path: Path,
    ) -> int:
        """
        Augment all intent classes and write to a JSONL file.

        Args:
            seed_data: Dict mapping intent class name to list of seed examples.
            output_path: Path to write the augmented JSONL file.

        Returns:
            Total number of augmented examples written.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        count = 0

        with open(output_path, "w", encoding="utf-8") as f:
            for intent_class, examples in seed_data.items():
                for aug in self.augment_intent_data(examples, intent_class):
                    f.write(json.dumps(aug, ensure_ascii=False) + "\n")
                    count += 1

        return count


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main() -> None:
    """CLI for running data augmentation."""
    import argparse

    parser = argparse.ArgumentParser(description="Augment training data using an LLM")
    parser.add_argument(
        "--input", "-i",
        type=Path,
        required=True,
        help="Path to seed JSONL file (or directory with per-class files)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        required=True,
        help="Output path for augmented JSONL",
    )
    parser.add_argument(
        "--model", "-m",
        default="gpt-4o-mini",
        help="LLM model to use for generation",
    )
    parser.add_argument(
        "--count", "-c",
        type=int,
        default=5,
        help="Variations per seed example",
    )
    args = parser.parse_args()

    # Load seed data
    seed_data: dict[str, list[dict[str, Any]]] = {}

    if args.input.is_dir():
        for jsonl_file in args.input.glob("*.jsonl"):
            intent = jsonl_file.stem.replace("_train", "").replace("_val", "")
            with open(jsonl_file, encoding="utf-8") as f:
                seed_data[intent] = [json.loads(line) for line in f if line.strip()]
    else:
        with open(args.input, encoding="utf-8") as f:
            all_examples = [json.loads(line) for line in f if line.strip()]
        for ex in all_examples:
            intent = ex.get("intent", "unknown")
            seed_data.setdefault(intent, []).append(ex)

    generator = DataGenerator(model=args.model, count_per_example=args.count)
    total = generator.augment_all(seed_data, args.output)
    print(f"Generated {total} augmented examples → {args.output}")


if __name__ == "__main__":
    main()

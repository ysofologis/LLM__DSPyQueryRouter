"""
DSPy Signatures for the Query Router.

Each signature defines the input/output schema for a single reasoning step.
Signatures are declarative — they describe *what* the module should do,
not *how* to prompt the model. The "how" is learned during compilation.
"""

from __future__ import annotations

import dspy


class ClassifyIntent(dspy.Signature):
    """
    Classify a user query into one of the predefined intent categories.

    Inputs:
        query (str): The raw user query to classify.

    Outputs:
        intent (str): One of: factual, opinion, code, creative, ambiguous, off_topic, unclear.
        confidence (float): Confidence score between 0.0 and 1.0.

    Examples of each class:
        - factual:    "What is the capital of France?"
        - opinion:   "Is Python better than Rust for backend development?"
        - code:      "Write a Python decorator that caches API responses."
        - creative:  "Write a haiku about debugging production systems."
        - ambiguous: "What are the requirements?" (lacks specificity)
        - off_topic:  "What's the weather in Tokyo?"
        - unclear:   "asdfgh" or "???" or gibberish
    """

    query = dspy.InputField(
        desc="The raw user query as typed by the user.",
        prefix="Query:",
    )
    intent = dspy.OutputField(
        desc=(
            "One of: factual, opinion, code, creative, ambiguous, off_topic, unclear. "
            "Choose the single best-fitting category based on the query content."
        ),
        prefix="Intent:",
    )
    confidence = dspy.OutputField(
        desc="Your confidence in this classification, from 0.0 (guessing) to 1.0 (certain).",
        prefix="Confidence:",
    )


class DetectAmbiguity(dspy.Signature):
    """
    Determine whether a user query is too vague or underspecified to answer directly.

    Inputs:
        query (str): The user query to evaluate.

    Outputs:
        is_ambiguous (bool): True if the query lacks the specificity needed to answer accurately.
        missing_context (str): If ambiguous, describe precisely what information is missing
                               or what question the user needs to answer first.
                               If not ambiguous, set to "None".

    Examples:
        - "What are the requirements?" → is_ambiguous=True, missing_context="The specific
          document, procedure, or regulation being referenced."
        - "How does it work?" → is_ambiguous=True, missing_context="The subject being
          referred to (what does 'it' mean?)"
        - "What is the boiling point of water?" → is_ambiguous=False, missing_context="None"
    """

    query = dspy.InputField(
        desc="The user query to evaluate for ambiguity.",
        prefix="Query:",
    )
    is_ambiguous = dspy.OutputField(
        desc=(
            "Boolean: true if the query lacks specificity, has unclear pronouns, "
            "or cannot be answered without additional context. "
            "False if the query is self-contained and answerable."
        ),
        prefix="Is Ambiguous:",
    )
    missing_context = dspy.OutputField(
        desc=(
            "If is_ambiguous is True: describe exactly what information is missing. "
            "If is_ambiguous is False: write 'None'."
        ),
        prefix="Missing Context:",
    )


class ReformulateQuery(dspy.Signature):
    """
    Rewrite a user query to be clearer and more effective for downstream retrieval or answering.

    Inputs:
        original_query (str): The user's original query.
        intent (str): The classified intent from ClassifyIntent.

    Outputs:
        reformulated_query (str): A rewritten version of the query that is clearer,
                                  more specific, and better suited for retrieval or answering.
                                  If no changes are needed, return the original unchanged.
        reformulation_reason (str): A brief explanation of what changed and why.
                                    Examples: "Added subject 'Python' for clarity",
                                    "No changes needed", "Out of scope — cannot reformulate".

    Behavior by intent:
        - factual:    Add specificity (e.g., time period, scope, source type)
        - opinion:    Clarify the question's scope and perspective being sought
        - code:       Ensure the programming language and task are explicit
        - creative:   Leave largely unchanged, ensure the creative form is clear
        - ambiguous:  Make explicit assumptions and state them as context
        - off_topic:  Return unchanged, set reason to "Out of scope"
        - unclear:    Return unchanged, set reason to "Cannot reformulate: input too unclear"
    """

    original_query = dspy.InputField(
        desc="The original user query.",
        prefix="Original Query:",
    )
    intent = dspy.InputField(
        desc="The classified intent category for this query.",
        prefix="Intent:",
    )
    reformulated_query = dspy.OutputField(
        desc=(
            "The rewritten query. If no changes are needed, repeat the original exactly. "
            "The reformulated version should be unambiguous and ready for retrieval."
        ),
        prefix="Reformulated Query:",
    )
    reformulation_reason = dspy.OutputField(
        desc=(
            "One short sentence explaining what changed and why. "
            "Examples: 'Specified Python as the target language.', "
            "'No changes needed — query is already clear.', "
            "'Out of scope — cannot be answered by the available knowledge base.'"
        ),
        prefix="Reason:",
    )

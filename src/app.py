"""
Gradio Demo UI for the DSPy Query Router.

Launch with:
    python -m src.app
    python -m src  (via __main__.py)

Features:
    - Query input box
    - Intent + confidence card
    - Ambiguity detection card
    - Reformulated query card
    - Trace viewer (toggle)
    - Examples gallery
    - Baseline comparison toggle (compiled vs. zero-shot)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

# ── Project root on path ──────────────────────────────────────────────────────
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

# Suppress Gradio deprecation noise
warnings.filterwarnings("ignore", category=DeprecationWarning)

import gradio as gr
import json

from src.pipeline import QueryRouter
from src.utils import (
    INTENT_DESCRIPTIONS,
    configure_dspy,
    get_settings,
    format_intent,
    format_reformulation_result,
)


# ── Pre-loaded Example Queries ─────────────────────────────────────────────────

EXAMPLES: list[dict] = [
    {
        "label": "🔍 Factual",
        "query": "What is the capital of France?",
    },
    {
        "label": "💬 Opinion",
        "query": "Is Python better than Rust for backend services?",
    },
    {
        "label": "💻 Code",
        "query": "Write a Python decorator that caches function results.",
    },
    {
        "label": "🎨 Creative",
        "query": "Write a haiku about debugging code.",
    },
    {
        "label": "⚠️ Ambiguous",
        "query": "What are the requirements?",
    },
    {
        "label": "⚠️ Ambiguous (pronoun)",
        "query": "How does it work?",
    },
    {
        "label": "🚫 Off-topic",
        "query": "What's the weather in Tokyo?",
    },
    {
        "label": "❓ Unclear",
        "query": "asdfgh",
    },
]


# ── UI Callbacks ───────────────────────────────────────────────────────────────

def route_query(
    query: str,
    use_compiled: bool,
) -> tuple[str, str, str, str, str, str]:
    """
    Process a query through the router and return formatted outputs.

    Returns:
        Tuple of (intent_html, confidence_html, ambiguity_html,
                  reformulation_html, trace_html, error_html)
    """
    if not query or not query.strip():
        return (
            _card("Intent", "❓ No query provided", "neutral"),
            _card("Confidence", "—", "neutral"),
            _card("Ambiguity", "—", "neutral"),
            _card("Reformulation", "—", "neutral"),
            "",
            "",
        )

    try:
        router = QueryRouter(use_compiled=use_compiled)
        result = router.route(query)

        # Intent card
        emoji_map = {
            "factual": "🔍",
            "opinion": "💬",
            "code": "💻",
            "creative": "🎨",
            "ambiguous": "⚠️",
            "off_topic": "🚫",
            "unclear": "❓",
        }
        emoji = emoji_map.get(result.intent, "❓")
        intent_html = _card(
            "Detected Intent",
            f"{emoji} **{result.intent.upper()}**",
            "info",
        )

        # Confidence card
        conf_pct = result.confidence * 100
        conf_color = "green" if result.confidence >= 0.8 else "yellow" if result.confidence >= 0.6 else "red"
        conf_html = _card(
            "Confidence",
            f'<span style="color: var(--{conf_color}-color)">{conf_pct:.0f}%</span>',
            "neutral",
        )

        # Ambiguity card
        if result.is_ambiguous:
            amb_html = _card(
                "⚠️ Ambiguous — Missing Context",
                f"*{result.missing_context}*",
                "warning",
            )
        else:
            amb_html = _card(
                "✅ Clear Query",
                "No ambiguity detected.",
                "success",
            )

        # Reformulation card
        reform_html = _card(
            "Reformulated Query",
            f"> {result.reformulated_query or result.query}\n\n_{result.reformulation_reason}_",
            "neutral",
        )

        # Trace card (formatted steps)
        trace_html = _format_trace(result.all_steps)

        return intent_html, conf_html, amb_html, reform_html, trace_html, ""

    except Exception as e:
        return (
            "",
            "",
            "",
            "",
            "",
            _error(f"Error processing query: {e}"),
        )


# ── UI Helpers ─────────────────────────────────────────────────────────────────

def _card(title: str, content: str, style: str = "neutral") -> str:
    """Build a styled card div."""
    border_colors = {
        "info": "#3b82f6",
        "success": "#22c55e",
        "warning": "#f59e0b",
        "neutral": "#6b7280",
        "error": "#ef4444",
    }
    border = border_colors.get(style, "#6b7280")
    return f"""
    <div style="
        border: 2px solid {border};
        border-radius: 8px;
        padding: 12px 16px;
        margin: 6px 0;
        background: #1a1a2e;
    ">
        <div style="font-size: 0.75rem; color: #9ca3af; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.05em;">
            {title}
        </div>
        <div style="font-size: 1rem; color: #f1f5f9;">
            {content}
        </div>
    </div>
    """


def _error(message: str) -> str:
    return f"""
    <div style="
        border: 2px solid #ef4444;
        border-radius: 8px;
        padding: 12px 16px;
        background: #1a1a2e;
        color: #ef4444;
        margin: 6px 0;
    ">
        ⚠️ {message}
    </div>
    """


def _format_trace(steps: list[dict]) -> str:
    """Format the pipeline trace as readable HTML."""
    if not steps:
        return "<p>No trace available.</p>"

    stage_icons = {
        "classify": "🏷️",
        "detect_ambiguity": "🔎",
        "reformulate": "✏️",
        "empty_check": "🚫",
    }

    lines = ['<div style="font-family: monospace; font-size: 0.85rem; color: #e2e8f0;">']

    for step in steps:
        icon = stage_icons.get(step["stage"], "📌")
        stage = step["stage"].replace("_", " ").title()

        lines.append(f'<div style="margin: 8px 0; padding: 6px 0; border-bottom: 1px solid #374151;">')
        lines.append(f'<strong>{icon} {stage}</strong>')

        output = step.get("output", {})
        if isinstance(output, dict):
            for key, val in output.items():
                if val and str(val).strip():
                    key_disp = key.replace("_", " ").title()
                    val_disp = str(val)[:200] + ("..." if len(str(val)) > 200 else "")
                    lines.append(f'  <div style="margin-left: 12px; color: #94a3b8;">{key_disp}: <span style="color: #38bdf8;">{val_disp}</span></div>')

        lines.append("</div>")

    lines.append("</div>")
    return "\n".join(lines)


# ── Gradio Interface ───────────────────────────────────────────────────────────

def build_interface() -> gr.Blocks:
    """Build the full Gradio interface."""

    with gr.Blocks(
        title="DSPy Query Router",
        theme=gr.themes.Slate(
            primary_hue="blue",
            secondary_hue="slate",
        ),
        css="""
        #header { text-align: center; padding: 10px; }
        .gradio-container { max-width: 900px !important; }
        """,
    ) as demo:

        gr.Markdown("""
        # 🚀 DSPy Query Router
        *Intent Classification & Query Reformulation — powered by DSPy compilation*
        """, elem_id="header")

        gr.Markdown("""
        This demo shows a **DSPy-powered query understanding pipeline** that:
        1. Classifies queries into 7 intent categories
        2. Detects ambiguity and identifies missing context
        3. Reformulates vague queries into clear, unambiguous forms

        Toggle **Compiled** to use DSPy-compiled modules (few-shot learned prompts) vs **Zero-Shot** for baseline comparison.
        """)

        with gr.Row():
            with gr.Column(scale=3):
                query_input = gr.Textbox(
                    label="Enter a query",
                    placeholder="e.g. What are the requirements?",
                    lines=3,
                    submit_btn=True,
                )

            with gr.Column(scale=1):
                use_compiled = gr.Checkbox(
                    label="Use Compiled Modules",
                    value=True,
                    info="Toggle: Compiled (DSPy-learned) vs Zero-Shot (baseline)",
                )
                run_btn = gr.Button("Route Query", variant="primary")

        gr.Markdown("### 📊 Results")

        with gr.Row():
            intent_output = gr.HTML(label="Intent")
            conf_output = gr.HTML(label="Confidence")

        with gr.Row():
            ambig_output = gr.HTML(label="Ambiguity")

        with gr.Row():
            reform_output = gr.HTML(label="Reformulated Query")

        with gr.Row():
            trace_toggle = gr.Checkbox(
                label="Show Pipeline Trace",
                value=False,
            )
        with gr.Row(visible=False) as trace_row:
            trace_output = gr.HTML(label="Pipeline Trace")

        error_output = gr.HTML(label="Error")

        # Wire up trace toggle
        trace_toggle.change(
            fn=lambda show: gr.update(visible=show),
            inputs=[trace_toggle],
            outputs=[trace_row],
        )

        # Process on submit or button click
        submit_fn = lambda q, compiled: route_query(q, compiled)

        query_input.submit(
            fn=submit_fn,
            inputs=[query_input, use_compiled],
            outputs=[intent_output, conf_output, ambig_output, reform_output, trace_output, error_output],
        )
        run_btn.click(
            fn=submit_fn,
            inputs=[query_input, use_compiled],
            outputs=[intent_output, conf_output, ambig_output, reform_output, trace_output, error_output],
        )

        gr.Markdown("### 🧪 Example Queries")
        gr.Examples(
            examples=[[ex["query"]] for ex in EXAMPLES],
            inputs=[query_input],
            label=None,
        )

        gr.Markdown("""
        ---
        **Portfolio Demo**: This project demonstrates DSPy compilation — replacing hand-written prompts with
        few-shot learned behavior. See the [README](README.md) for the full methodology.
        """)

    return demo


# ── Entry Point ───────────────────────────────────────────────────────────────

def main() -> None:
    settings = get_settings()
    configure_dspy(tracing=settings.tracing.enabled)

    demo = build_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
    )


if __name__ == "__main__":
    main()

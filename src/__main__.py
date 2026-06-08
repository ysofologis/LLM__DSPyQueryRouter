"""
Entry point for: python -m src

Runs the Gradio demo UI.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path for the app module
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src import configure_dspy, get_settings  # noqa: E402


def main() -> None:
    """Configure DSPy and launch the Gradio UI."""
    settings = get_settings()
    print(f"DSPy Query Router v0.1.0")
    print(f"LM: {settings.lm.base_url}/{settings.lm.model}")
    print(f"LangSmith tracing: {'enabled' if settings.tracing.enabled else 'disabled'}")

    # Configure DSPy before importing the app (which uses DSPy modules)
    configure_dspy(tracing=settings.tracing.enabled)

    # Launch the Gradio app
    from src.app import main as app_main

    app_main()


if __name__ == "__main__":
    main()

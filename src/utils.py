"""
DSPy Query Router — Utility helpers.

LM client setup, DSPy configuration, LangSmith wiring, and general helpers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Environment ────────────────────────────────────────────────────────────────

# Load .env from project root (one level up from src/)
_project_root = Path(__file__).parent.parent
_env_path = _project_root / ".env"
if _env_path.exists():
    load_dotenv(_env_path)
else:
    load_dotenv()  # try default search paths


# ── Settings ──────────────────────────────────────────────────────────────────

class LMSettings(BaseSettings):
    """Language model configuration."""

    model_config = SettingsConfigDict(env_prefix="LM_", extra="allow")

    base_url: str = Field(
        default="http://localhost:11434/v1",
        description="OpenAI-compatible base URL (Ollama, LiteLLM, etc.)",
    )
    model: str = Field(
        default="llama3",
        description="Model name as recognized by the provider",
    )
    api_key: Optional[str] = Field(default=None)


class TracingSettings(BaseSettings):
    """LangSmith tracing configuration."""

    model_config = SettingsConfigDict(env_prefix="LANGSMITH_", extra="allow")

    enabled: bool = Field(default=False)
    api_key: Optional[str] = Field(default=None)
    project: str = Field(default="dspy-query-router")


class EmbeddingSettings(BaseSettings):
    """Embedding model configuration (for SBERT evaluation)."""

    model_config = SettingsConfigDict(env_prefix="EMBEDDING_", extra="allow")

    base_url: str = Field(
        default="http://localhost:11434/v1",
        description="OpenAI-compatible embedding endpoint",
    )
    model: str = Field(default="jina-embeddings-v3")
    api_key: Optional[str] = Field(default=None)


class CompilationSettings(BaseSettings):
    """Compilation-specific settings."""

    model_config = SettingsConfigDict(env_prefix="COMPILATION_", extra="allow")

    model: str = Field(
        default="gpt-4o-mini",
        description="Model used during DSPy compilation",
    )
    evaluation_model: str = Field(
        default="gpt-4o",
        description="Model used during evaluation",
    )
    mipro_trials: int = Field(default=30, ge=1, le=100)


class PathSettings(BaseSettings):
    """File and directory paths."""

    model_config = SettingsConfigDict(env_prefix="", extra="allow")

    intent_train_path: Path = Field(default=Path("data/intent_train.jsonl"))
    intent_val_path: Path = Field(default=Path("data/intent_val.jsonl"))
    reformulation_train_path: Path = Field(default=Path("data/reformulation_train.jsonl"))
    compiled_dir: Path = Field(default=Path("compiled"))
    results_dir: Path = Field(default=Path("results"))
    traces_dir: Path = Field(default=Path("traces"))


class Settings(BaseSettings):
    """Top-level settings aggregating all sub-sections."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
    )

    lm: LMSettings = Field(default_factory=LMSettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    compilation: CompilationSettings = Field(default_factory=CompilationSettings)
    paths: PathSettings = Field(default_factory=PathSettings)


# ── Singleton ─────────────────────────────────────────────────────────────────

_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Return the global settings instance (lazy-loaded)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


# ── DSPy LM Setup ────────────────────────────────────────────────────────────

_lm_cache: dict[str, object] = {}


def get_lm(
    model: Optional[str] = None,
    *,
    temperature: float = 0.0,
    cache: bool = True,
) -> "dspy.LM":
    """
    Return a configured DSPy LM (OpenAI-compatible).

    Supports Ollama, LiteLLM proxy, or direct OpenAI.
    Results are cached so repeated calls return the same instance.

    Args:
        model: Model name. Defaults to settings.lm.model.
        temperature: Sampling temperature.
        cache: Whether to use the cache. Set False for compilation-specific LMs.
    """
    import dspy

    settings = get_settings()
    model = model or settings.lm.model
    cache_key = f"{model}:{temperature}"

    if cache and cache_key in _lm_cache:
        return _lm_cache[cache_key]  # type: ignore[return-value]

    lm_kwargs: dict[str, object] = {
        "model": model,
        "temperature": temperature,
    }

    base_url = settings.lm.base_url
    api_key = settings.lm.api_key

    # Detect provider from URL to set correct DSPy LM class
    url_lower = base_url.lower()

    if "openai.com" in url_lower and "azure" not in url_lower:
        # Direct OpenAI
        lm_kwargs["api_key"] = api_key or os.environ.get("OPENAI_API_KEY", "")
    elif "ollama" in url_lower:
        # Ollama — uses OpenAI compat endpoint
        lm_kwargs["api_key"] = "ollama"  # Ollama ignores api_key
        lm_kwargs["base_url"] = base_url.rstrip("/v1") + "/v1"
    else:
        # LiteLLM proxy or other OpenAI-compatible
        lm_kwargs["api_key"] = api_key or "fake-key"
        lm_kwargs["base_url"] = base_url.rstrip("/v1") + "/v1"

    lm: "dspy.LM" = dspy.LM(**lm_kwargs)  # type: ignore[arg-type]

    if cache:
        _lm_cache[cache_key] = lm

    return lm


def configure_dspy(
    model: Optional[str] = None,
    *,
    tracing: Optional[bool] = None,
) -> "dspy.LM":
    """
    Configure DSPy settings and return the primary LM.

    This is the main entry point for LM setup in other modules.
    """
    import dspy

    settings = get_settings()

    # Determine tracing
    if tracing is None:
        tracing = settings.tracing.enabled

    # Build LangSmith annotations if key is available
    langsmith_config: dict[str, object] = {}
    if tracing and settings.tracing.api_key:
        langsmith_config = {
            "langsmith_api_key": settings.tracing.api_key,
            "langsmith_project": settings.tracing.project,
        }

    lm = get_lm(model=model, temperature=0.0, cache=False)

    dspy.settings.configure(
        lm=lm,
        tracing=tracing,
        **langsmith_config,
    )

    return lm


# ── Formatting Helpers ────────────────────────────────────────────────────────

INTENT_DESCRIPTIONS: dict[str, str] = {
    "factual": "🔍 Factual — seeking knowledge or information",
    "opinion": "💬 Opinion — seeking perspective or advice",
    "code": "💻 Code — programming or technical request",
    "creative": "🎨 Creative — generating content",
    "ambiguous": "⚠️ Ambiguous — lacks specificity, needs clarification",
    "off_topic": "🚫 Off-topic — out of scope",
    "unclear": "❓ Unclear — cannot determine intent",
}


def format_intent(intent: str, confidence: float) -> str:
    """Format an intent + confidence pair as a readable string."""
    desc = INTENT_DESCRIPTIONS.get(intent, intent)
    pct = confidence * 100
    return f"{desc} ({pct:.0f}% confidence)"


def format_reformulation_result(
    reformulated: str,
    reason: str,
    original: str,
) -> str:
    """Format a reformulation result as a markdown string."""
    if reformulated == original or "no change" in reason.lower():
        return f"**No reformulation needed**\n\n> {original}\n\n_{reason}_"
    return (
        f"**Original:**\n> {original}\n\n"
        f"**Reformulated:**\n> {reformulated}\n\n"
        f"_{reason}_"
    )


# ── Intent Taxonomy ───────────────────────────────────────────────────────────

INTENT_CLASSES = [
    "factual",
    "opinion",
    "code",
    "creative",
    "ambiguous",
    "off_topic",
    "unclear",
]

VALID_INTENTS = set(INTENT_CLASSES)


def is_valid_intent(intent: str) -> bool:
    """Return True if the given intent string is a valid taxonomy class."""
    return intent.strip().lower() in VALID_INTENTS


def normalize_intent(intent: str) -> str:
    """Normalize an intent string to the canonical lowercase form."""
    return intent.strip().lower()

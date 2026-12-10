"""Provider configuration. Every provider speaks the OpenAI chat-completions
protocol, so one client class covers Ollama, Gemini, Groq and OpenRouter."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key: str | None
    model: str
    # Price per 1M tokens (input, output) used for the "would have cost" figure.
    list_price: tuple[float, float] = (0.0, 0.0)


# Reference list prices used only to show what a call would cost on a paid API.
REFERENCE_PRICE = (0.15, 0.60)  # USD per 1M tokens, small hosted model


def load_providers() -> list[ProviderConfig]:
    """Providers are enabled by env vars, in priority order."""
    out: list[ProviderConfig] = []
    if os.getenv("OLLAMA_MODEL"):
        out.append(ProviderConfig(
            "ollama", os.getenv("OLLAMA_URL", "http://localhost:11434/v1"),
            None, os.environ["OLLAMA_MODEL"], REFERENCE_PRICE))
    if os.getenv("GROQ_API_KEY"):
        out.append(ProviderConfig(
            "groq", "https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"],
            os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"), REFERENCE_PRICE))
    if os.getenv("GEMINI_API_KEY"):
        out.append(ProviderConfig(
            "gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
            os.environ["GEMINI_API_KEY"],
            os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), REFERENCE_PRICE))
    if os.getenv("OPENROUTER_API_KEY"):
        out.append(ProviderConfig(
            "openrouter", "https://openrouter.ai/api/v1", os.environ["OPENROUTER_API_KEY"],
            os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.2-3b-instruct:free"),
            REFERENCE_PRICE))
    return out


def mock_enabled() -> bool:
    """The mock provider keeps the demo working with no keys at all."""
    return os.getenv("GATEWAY_ENABLE_MOCK", "1") == "1"

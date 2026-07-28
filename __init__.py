"""OpenAI web search plugin for Hermes Agent."""

from __future__ import annotations

from .provider import OpenAIWebSearchProvider


def register(ctx) -> None:
    """Register the openai provider with the plugin context."""
    ctx.register_web_search_provider(OpenAIWebSearchProvider())

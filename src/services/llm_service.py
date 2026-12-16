"""LangChain LLM service wrapper with safe environment config and deterministic fallback."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config.settings import get_settings

logger = logging.getLogger(__name__)


def get_chat_model() -> Any | None:
    """Instantiate a LangChain chat model from environment settings, or return None."""
    settings = get_settings()
    if not settings.has_llm_key:
        return None

    try:
        if settings.llm_provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(
                api_key=settings.groq_api_key,
                model=settings.groq_model,
                temperature=0.2,
            )
        if settings.llm_provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                api_key=settings.openai_api_key,
                model=settings.openai_model,
                temperature=0.2,
            )
    except Exception as exc:
        logger.warning("Gagal menginisialisasi LLM (%s): %s", settings.llm_provider, exc)
    return None


def generate_grounded_narrative(
    system_prompt: str,
    user_prompt: str,
    fallback_text: str,
) -> tuple[str, str]:
    """Generate text via LangChain LLM if configured, else return deterministic fallback.

    Returns:
        (text, mode) where mode is 'llm:<provider>' or 'deterministic_fallback'.
    """
    settings = get_settings()
    model = get_chat_model()
    if model is None:
        return fallback_text, "deterministic_fallback"

    try:
        response = model.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        content = getattr(response, "content", "")
        if isinstance(content, str) and content.strip():
            return content.strip(), f"llm:{settings.llm_provider}"
    except Exception as exc:
        logger.warning("Pemanggilan LLM gagal, menggunakan fallback deterministik: %s", exc)

    return fallback_text, "deterministic_fallback"

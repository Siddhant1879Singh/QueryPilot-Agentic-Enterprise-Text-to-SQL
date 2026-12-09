"""Configurable LLM provider factory and JSON/text invocation helpers."""

import json
import logging
import re
from typing import Any, Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from querypilot.config import Settings, get_settings

logger = logging.getLogger(__name__)


class BaseLLMClient(Protocol):
    """Protocol for LLM clients used by QueryPilot agent nodes."""

    def invoke_text(self, system_prompt: str, user_prompt: str) -> str: ...

    def invoke_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]: ...


def _extract_json_block(raw: str) -> str:
    """Strip markdown code fences if present and isolate JSON object."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class LangChainLLMClient:
    """Wrapper around any LangChain BaseChatModel."""

    def __init__(self, model: BaseChatModel) -> None:
        self.model = model

    def invoke_text(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = self.model.invoke(messages)
        content = response.content
        if isinstance(content, list):
            parts = [
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            ]
            return "\n".join(parts).strip()
        return str(content).strip()

    def invoke_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        raw = self.invoke_text(system_prompt, user_prompt)
        cleaned = _extract_json_block(raw)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse LLM JSON output (%s): %s", exc, raw[:300])
            raise ValueError(f"LLM did not return valid JSON: {exc}") from exc


def create_llm_client(settings: Settings | None = None) -> LangChainLLMClient:
    """Instantiate a configurable LLM client from Settings."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": cfg.llm_model,
            "temperature": cfg.llm_temperature,
        }
        if cfg.llm_api_key:
            kwargs["api_key"] = cfg.llm_api_key
        if cfg.llm_base_url:
            kwargs["base_url"] = cfg.llm_base_url
        return LangChainLLMClient(ChatOpenAI(**kwargs))

    if provider == "openai_compatible":
        from langchain_openai import ChatOpenAI

        return LangChainLLMClient(
            ChatOpenAI(
                model=cfg.llm_model,
                temperature=cfg.llm_temperature,
                api_key=cfg.llm_api_key or "not-needed",
                base_url=cfg.llm_base_url or "http://localhost:11434/v1",
            )
        )

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        kwargs = {
            "model": cfg.llm_model,
            "temperature": cfg.llm_temperature,
        }
        if cfg.llm_api_key:
            kwargs["api_key"] = cfg.llm_api_key
        return LangChainLLMClient(ChatAnthropic(**kwargs))

    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {
            "model": cfg.llm_model,
            "temperature": cfg.llm_temperature,
        }
        if cfg.llm_api_key:
            kwargs["google_api_key"] = cfg.llm_api_key
        return LangChainLLMClient(ChatGoogleGenerativeAI(**kwargs))

    raise ValueError(f"Unsupported LLM provider: {provider}")

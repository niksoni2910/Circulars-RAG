"""Unified OpenAI-compatible LLM client with robust JSON parsing."""

import json
import re
import logging
from typing import Any, Dict, List, Optional

from openai import OpenAI

from ..config import LLMConfig

logger = logging.getLogger(__name__)


class LLMClient:
    """Wrapper around OpenAI-compatible chat completions (OpenAI, Gemini, Ollama, vLLM)."""

    def __init__(self, config: LLMConfig):
        self.config = config
        api_key = config.api_key or "ollama"
        self.client = OpenAI(
            api_key=api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        """Send a chat completion request and return the response text."""
        target_model = model or self.config.model_name
        kwargs: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if "localhost:11434" in self.config.base_url or "127.0.0.1:11434" in self.config.base_url:
            # Gemma 4's reasoning can consume a short JSON response budget.
            kwargs["reasoning_effort"] = "none"

        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Some local OpenAI-compatible servers don't support response_format=json_object
            if json_mode and "response_format" in str(exc).lower():
                kwargs.pop("response_format", None)
                response = self.client.chat.completions.create(**kwargs)
            else:
                raise

        content = response.choices[0].message.content or ""
        return content.strip()

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Any:
        """Send a chat completion request and parse JSON from the response."""
        raw = self.chat(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        return extract_json(raw)


def extract_json(text: str) -> Any:
    """Extract and parse JSON from an LLM response, stripping markdown fences if present."""
    cleaned = text.strip()

    # Strip ```json ... ``` or ``` ... ``` fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fallback: find outermost { ... } or [ ... ]
    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            candidate = cleaned[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Failed to parse JSON from LLM output:\n{text[:500]}")

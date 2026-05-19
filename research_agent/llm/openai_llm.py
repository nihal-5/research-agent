"""OpenAI implementation of the LLM interface.

Supports both classic chat-completions models (gpt-4o family) and reasoning
models (gpt-5/o-series). Reasoning is auto-detected from the model name; an
explicit `OPENAI_REASONING_EFFORT` overrides the default effort.

Replace this file (or write a sibling) when wiring up a local model.
"""

from __future__ import annotations

import json
import logging
import re

from openai import AsyncOpenAI

from research_agent.config import Settings
from research_agent.llm.base import LLM, Message

log = logging.getLogger(__name__)

# Model families that use the Responses-style params: max_completion_tokens,
# no `temperature`, optional `reasoning_effort`.
_REASONING_MODEL = re.compile(r"^(gpt-5|o1|o3|o4)\b", re.IGNORECASE)


class OpenAILLM(LLM):
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.settings = settings
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model
        self.is_reasoning = bool(_REASONING_MODEL.match(self.model))
        self.reasoning_effort = (settings.openai_reasoning_effort or "").strip().lower()

    def _build_kwargs(self, messages: list[Message], temperature: float,
                      max_tokens: int, *, json_mode: bool) -> dict:
        kwargs: dict = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
        }
        if self.is_reasoning:
            # Reasoning models reject `temperature` and `max_tokens`.
            kwargs["max_completion_tokens"] = max_tokens
            if self.reasoning_effort:
                kwargs["reasoning_effort"] = self.reasoning_effort
        else:
            kwargs["temperature"] = temperature
            kwargs["max_tokens"] = max_tokens
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    async def complete(self, messages: list[Message], *, temperature: float = 0.2,
                       max_tokens: int = 2048) -> str:
        resp = await self._client.chat.completions.create(
            **self._build_kwargs(messages, temperature, max_tokens, json_mode=False)
        )
        return (resp.choices[0].message.content or "").strip()

    async def complete_json(self, messages: list[Message], *, temperature: float = 0.0,
                            max_tokens: int = 1024) -> dict:
        resp = await self._client.chat.completions.create(
            **self._build_kwargs(messages, temperature, max_tokens, json_mode=True)
        )
        text = (resp.choices[0].message.content or "{}").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            log.warning("LLM returned non-JSON despite json_object mode: %r", text[:200])
            return {}

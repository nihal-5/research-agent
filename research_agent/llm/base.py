"""Minimal LLM abstraction so we can swap OpenAI for a local model later.

Any local-LLM impl just needs to implement `complete()` and `complete_json()`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    role: Role
    content: str

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


class LLM(ABC):
    @abstractmethod
    async def complete(self, messages: list[Message], *, temperature: float = 0.2,
                       max_tokens: int = 2048) -> str:
        ...

    @abstractmethod
    async def complete_json(self, messages: list[Message], *, temperature: float = 0.0,
                            max_tokens: int = 1024) -> dict:
        """Return a parsed JSON object. Implementations must coerce the
        model into producing valid JSON (response_format, grammar, etc.)."""
        ...

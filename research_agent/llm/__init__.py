from research_agent.llm.base import LLM, Message
from research_agent.llm.openai_llm import OpenAILLM

__all__ = ["LLM", "Message", "OpenAILLM", "get_llm"]


def get_llm(settings=None):
    """Factory — swap this when you plug in a local model."""
    from research_agent.config import get_settings
    settings = settings or get_settings()
    return OpenAILLM(settings)

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    openai_reasoning_effort: str = Field(default="", alias="OPENAI_REASONING_EFFORT")

    searxng_url: str = Field(default="http://localhost:8080", alias="SEARXNG_URL")

    max_results_per_query: int = Field(default=8, alias="MAX_RESULTS_PER_QUERY")
    max_pages_to_fetch: int = Field(default=6, alias="MAX_PAGES_TO_FETCH")
    fetch_timeout_seconds: float = Field(default=15.0, alias="FETCH_TIMEOUT_SECONDS")
    enable_playwright: bool = Field(default=True, alias="ENABLE_PLAYWRIGHT")
    enable_wayback: bool = Field(default=True, alias="ENABLE_WAYBACK")
    per_page_char_limit: int = Field(default=8000, alias="PER_PAGE_CHAR_LIMIT")
    total_context_char_budget: int = Field(default=40000, alias="TOTAL_CONTEXT_CHAR_BUDGET")

    blocked_domains: str = Field(
        default="youtube.com,tiktok.com,pinterest.com,instagram.com,facebook.com",
        alias="BLOCKED_DOMAINS",
    )

    user_agent: str = Field(
        default="Mozilla/5.0 (compatible; ResearchAgent/0.1; +https://example.com/bot)",
        alias="USER_AGENT",
    )

    @property
    def blocked_domain_set(self) -> set[str]:
        return {d.strip().lower() for d in self.blocked_domains.split(",") if d.strip()}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

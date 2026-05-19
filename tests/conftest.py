import pytest


@pytest.fixture(autouse=True)
def _no_env_file(monkeypatch, tmp_path):
    """Stop pydantic-settings from loading the user's real .env during tests."""
    monkeypatch.chdir(tmp_path)

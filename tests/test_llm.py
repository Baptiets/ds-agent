import pytest

from ds_agent.config import Settings
from ds_agent.llm import GEMINI_BASE_URL, MissingAPIKeyError, get_llm, llm_connection


def make(**kwargs) -> Settings:
    # _env_file=None : le test ne doit pas dépendre d'un .env local.
    return Settings(_env_file=None, **kwargs)


def test_gemini_uses_its_openai_compatible_endpoint():
    conn = llm_connection(make(ds_agent_provider="gemini", gemini_api_key="k"))
    assert conn == {"base_url": GEMINI_BASE_URL, "api_key": "k"}


def test_gemini_without_key_is_explicit():
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        llm_connection(make(ds_agent_provider="gemini", gemini_api_key=None))


def test_ollama_needs_no_key():
    conn = llm_connection(make(ds_agent_provider="ollama", ollama_base_url="http://h:1/v1"))
    assert conn["base_url"] == "http://h:1/v1"


def test_default_model_depends_on_provider():
    assert make(ds_agent_provider="ollama").model_name == "qwen3:8b"
    assert make(ds_agent_provider="gemini", ds_agent_model="gemini-x").model_name == "gemini-x"


def test_get_llm_builds_a_chat_model():
    llm = get_llm(make(ds_agent_provider="gemini", gemini_api_key="k"))
    assert llm.model_name == "gemini-2.5-flash"

import pytest

from ds_agent.config import Settings
from ds_agent.llm import MissingAPIKeyError, get_llm, llm_connection


def make(**kwargs) -> Settings:
    # _env_file=None : le test ne doit pas dépendre d'un .env local.
    return Settings(_env_file=None, **kwargs)


def test_gemini_uses_the_native_google_integration():
    # Nécessaire pour les « thought signatures » des modèles Gemini 3.
    llm = get_llm(make(ds_agent_provider="gemini", gemini_api_key="k"))
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"
    assert "gemini-3.6-flash" in llm.model


def test_gemini_without_key_is_explicit():
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        get_llm(make(ds_agent_provider="gemini", gemini_api_key=None))


def test_ollama_needs_no_key():
    conn = llm_connection(make(ds_agent_provider="ollama", ollama_base_url="http://h:1/v1"))
    assert conn["base_url"] == "http://h:1/v1"


def test_ollama_uses_the_openai_compatible_client():
    llm = get_llm(make(ds_agent_provider="ollama"))
    assert type(llm).__name__ == "ChatOpenAI"
    assert llm.model_name == "qwen3:8b"


def test_default_model_depends_on_provider():
    assert make(ds_agent_provider="ollama").model_name == "qwen3:8b"
    assert make(ds_agent_provider="gemini", ds_agent_model="gemini-x").model_name == "gemini-x"

"""Création du modèle de chat et des embeddings (OpenAI via LangChain)."""

from __future__ import annotations

from ds_agent.config import Settings, get_settings


class MissingAPIKeyError(RuntimeError):
    pass


def get_llm(settings: Settings | None = None):
    settings = settings or get_settings()
    if not settings.openai_api_key:
        raise MissingAPIKeyError("OPENAI_API_KEY n'est pas définie (voir .env.example).")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.ds_agent_model,
        temperature=settings.ds_agent_temperature,
        api_key=settings.openai_api_key,
    )


def get_embeddings(settings: Settings | None = None):
    """Renvoie un modèle d'embeddings OpenAI si activé, sinon None (le RAG utilise alors TF-IDF)."""
    settings = settings or get_settings()
    if not settings.ds_agent_use_embeddings:
        return None
    if not settings.openai_api_key:
        raise MissingAPIKeyError("DS_AGENT_USE_EMBEDDINGS=true nécessite OPENAI_API_KEY.")
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=settings.ds_agent_embedding_model, api_key=settings.openai_api_key)

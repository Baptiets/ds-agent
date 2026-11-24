"""Création du modèle de chat et des embeddings.

Les trois fournisseurs exposent une API compatible OpenAI : on utilise donc toujours
`ChatOpenAI` de LangChain, en changeant seulement l'adresse (`base_url`) et la clé.
Changer de modèle = changer DS_AGENT_PROVIDER dans le .env, sans toucher au code.
"""

from __future__ import annotations

from ds_agent.config import Settings, get_settings

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class MissingAPIKeyError(RuntimeError):
    pass


def llm_connection(settings: Settings) -> dict[str, str | None]:
    """Renvoie l'adresse et la clé à utiliser pour le fournisseur choisi."""
    provider = settings.ds_agent_provider
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY n'est pas définie (clé gratuite sur https://aistudio.google.com/apikey, voir .env.example)."
            )
        return {"base_url": GEMINI_BASE_URL, "api_key": settings.gemini_api_key}
    if provider == "ollama":
        # Ollama n'a pas besoin de clé, mais le client OpenAI en exige une non vide.
        return {"base_url": settings.ollama_base_url, "api_key": "ollama"}
    if not settings.openai_api_key:
        raise MissingAPIKeyError("OPENAI_API_KEY n'est pas définie (voir .env.example).")
    return {"base_url": None, "api_key": settings.openai_api_key}


def get_llm(settings: Settings | None = None):
    settings = settings or get_settings()
    connection = llm_connection(settings)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.model_name,
        temperature=settings.ds_agent_temperature,
        max_retries=5,  # relance automatique, utile avec les limites des offres gratuites (erreur 429)
        **connection,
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

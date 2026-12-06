"""Création du modèle de chat et des embeddings.

Changer de modèle = changer DS_AGENT_PROVIDER dans le .env, sans toucher au code.

- Ollama et OpenAI : `ChatOpenAI` de LangChain (Ollama expose une API compatible OpenAI).
- Gemini : `ChatGoogleGenerativeAI`, l'intégration native de Google. Les modèles Gemini 3
  joignent une « thought signature » à chaque demande d'outil, qu'il faut renvoyer au tour
  suivant (sinon erreur 400). L'API compatible OpenAI la perd en route ; l'intégration
  native la conserve dans l'AIMessage, que la boucle d'agent renvoie tel quel.
"""

from __future__ import annotations

from ds_agent.config import Settings, get_settings

class MissingAPIKeyError(RuntimeError):
    pass


def gemini_api_key(settings: Settings) -> str:
    if not settings.gemini_api_key:
        raise MissingAPIKeyError(
            "GEMINI_API_KEY n'est pas définie (clé gratuite sur https://aistudio.google.com/apikey, voir .env.example)."
        )
    return settings.gemini_api_key


def llm_connection(settings: Settings) -> dict[str, str | None]:
    """Adresse et clé pour les fournisseurs compatibles OpenAI (ollama, openai)."""
    provider = settings.ds_agent_provider
    if provider == "ollama":
        # Ollama n'a pas besoin de clé, mais le client OpenAI en exige une non vide.
        return {"base_url": settings.ollama_base_url, "api_key": "ollama"}
    if not settings.openai_api_key:
        raise MissingAPIKeyError("OPENAI_API_KEY n'est pas définie (voir .env.example).")
    return {"base_url": None, "api_key": settings.openai_api_key}


def get_llm(settings: Settings | None = None):
    settings = settings or get_settings()
    if settings.ds_agent_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.model_name,
            google_api_key=gemini_api_key(settings),
            # Pas de température : les modèles Gemini 3 ont des réglages d'échantillonnage fixes.
            max_retries=5,  # relance automatique, utile avec les limites de l'offre gratuite (erreur 429)
        )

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

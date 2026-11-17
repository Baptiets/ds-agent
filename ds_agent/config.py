"""Configuration lue depuis les variables d'environnement (ou un fichier .env)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Clé lue directement par langchain-openai ; déclarée ici pour pouvoir vérifier sa présence.
    openai_api_key: str | None = None

    # Modèle de chat utilisé par l'agent (doit supporter le tool calling).
    ds_agent_model: str = "gpt-4.1-mini"
    ds_agent_temperature: float = 0.0

    # Nombre maximal d'itérations de la boucle d'agent.
    ds_agent_max_steps: int = 12

    # RAG : TF-IDF local par défaut (gratuit, hors ligne) ou embeddings OpenAI.
    ds_agent_use_embeddings: bool = False
    ds_agent_embedding_model: str = "text-embedding-3-small"

    # Dossier où sont écrits les graphiques produits par l'agent.
    ds_agent_output_dir: Path = Path("outputs")

    # Taille maximale d'un CSV envoyé à l'API (en Mo).
    ds_agent_max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()

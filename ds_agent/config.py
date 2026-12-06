"""Configuration lue depuis les variables d'environnement (ou un fichier .env)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["gemini", "ollama", "openai"]

# Modèle utilisé par défaut pour chaque fournisseur (tous supportent le tool calling).
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.6-flash",
    "ollama": "qwen3:8b",
    "openai": "gpt-4.1-mini",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Fournisseur du LLM : gemini (gratuit via AI Studio), ollama (local, gratuit) ou openai (payant).
    ds_agent_provider: Provider = "gemini"

    # Clés API, lues seulement pour le fournisseur choisi.
    gemini_api_key: str | None = None
    openai_api_key: str | None = None

    # Adresse du serveur Ollama (API compatible OpenAI).
    ollama_base_url: str = "http://localhost:11434/v1"

    # Modèle de chat ; vide = modèle par défaut du fournisseur (DEFAULT_MODELS).
    ds_agent_model: str | None = None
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

    @property
    def model_name(self) -> str:
        return self.ds_agent_model or DEFAULT_MODELS[self.ds_agent_provider]


@lru_cache
def get_settings() -> Settings:
    return Settings()

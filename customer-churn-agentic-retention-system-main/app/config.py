"""Centralized, environment-driven configuration (Phase 3: Configuration Management).

All paths and tunables live here instead of being scattered as string literals across
services/agents, and are overridable via a .env file or real environment variables.
"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Customer Churn Retention System"
    log_level: str = "INFO"

    # --- ML artifacts ---
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    model_path: Path = PROJECT_ROOT / "artifacts" / "model.pkl"
    preprocessor_path: Path = PROJECT_ROOT / "artifacts" / "preprocessor.pkl"
    metadata_path: Path = PROJECT_ROOT / "artifacts" / "metadata.json"

    # --- Explainability ---
    shap_top_n_factors: int = 3
    low_risk_threshold: float = 0.3
    high_risk_threshold: float = 0.6

    # --- RAG / vector store ---
    knowledge_base_dir: Path = PROJECT_ROOT / "knowledge_base"
    vector_store_dir: Path = PROJECT_ROOT / "vector_store"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval_top_k: int = 3

    # --- Agentic / LLM ---
    groq_api_key: str | None = None
    groq_model_name: str = "llama-3.3-70b-versatile"

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_allow_origins: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()

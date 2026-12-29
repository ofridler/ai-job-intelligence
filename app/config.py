from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "ai-job-intelligence"
    environment: str = "dev"
    log_level: str = "INFO"
    llm_api_key: SecretStr | None = None
    llm_model: str = "claude-haiku-5-5"
    # SecretStr because the URL carries the password; matches docker-compose dev defaults.
    database_url: SecretStr = SecretStr("postgresql://app:app@localhost:5432/job_intelligence")
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "voyage-4-lite"


@lru_cache
def get_settings() -> Settings:
    return Settings()

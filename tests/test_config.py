from app.config import Settings


def test_settings_defaults(monkeypatch):
    for var in ("APP_NAME", "ENVIRONMENT", "LOG_LEVEL", "LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    settings = Settings(_env_file=None)
    assert settings.app_name == "ai-job-intelligence"
    assert settings.environment == "dev"
    assert settings.log_level == "INFO"
    assert settings.llm_api_key is None


def test_settings_env_override(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-secret")
    settings = Settings(_env_file=None)
    assert settings.environment == "prod"
    assert settings.log_level == "DEBUG"
    assert settings.llm_api_key.get_secret_value() == "sk-test-secret"
    assert "sk-test-secret" not in repr(settings)

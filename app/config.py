from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings come from .env locally and from environment variables on Render."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # API keys (required: the app refuses to start without them)
    groq_api_key: str
    tavily_api_key: str

    # Used from Step 7 onwards
    database_url: str = ""

    # Models: "smart" plans, verifies and writes. "fast" extracts facts.
    smart_model: str = "openai/gpt-oss-120b"
    fast_model: str = "openai/gpt-oss-20b"

    # Groq free tier allows 10 requests per minute per model. Stay below it.
    requests_per_minute: int = 8

    # Research limits: these keep one run cheap
    max_sub_questions: int = 3
    results_per_query: int = 3
    max_research_rounds: int = 2
    
    # Protects your free AI quota once the app is public
    daily_run_limit: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
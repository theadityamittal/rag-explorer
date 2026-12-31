"""Settings, read from the environment or a .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Everything Sherpa needs to start. The rest is chosen in Slack, in the setup form."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    slack_bot_token: str = Field(default="", repr=False)
    slack_app_token: str = Field(default="", repr=False)
    slack_api_url: str = "https://slack.com/api/"  # the simulator changes this

    # The AI model. See PROVIDERS in ai/providers.py for the names and their defaults
    ai_provider: str = "ollama"
    ai_model: str = ""
    ai_api_key: str = Field(default="", repr=False)
    ai_base_url: str = ""
    ai_timeout: float = 0  # seconds
    ollama_url: str = "http://localhost:11434"  # compose.yaml sets this for Docker
    ai_think: str = ""  # "off" is faster, "on" more careful, empty is up to the model
    ai_context: int = 16_384  # tokens a model on this computer must be able to hold

    # Asked when the first one fails, once a coordinator allows it in the setup form
    backup_ai_provider: str = ""
    backup_ai_model: str = ""
    backup_ai_api_key: str = Field(default="", repr=False)
    backup_ai_base_url: str = ""

    data_dir: Path = Path("data")
    workers: int = 4
    max_pages: int = 60
    messages_per_person_per_day: int = 50
    messages_per_day: int = 500

    @property
    def database_path(self) -> Path:
        return self.data_dir / "sherpa.db"

    @property
    def backup_dir(self) -> Path:
        return self.data_dir / "backups"

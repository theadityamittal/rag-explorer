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

    # Search by meaning. Empty means the same service as above, and "off" words alone
    search_provider: str = ""
    search_model: str = ""
    search_api_key: str = Field(default="", repr=False)
    search_base_url: str = ""

    # Where its vectors live. Empty means Sherpa's own file. Otherwise chroma, qdrant or
    # postgres, and its address, which for Postgres has the password in it
    vector_store: str = ""
    vector_store_url: str = Field(default="", repr=False)
    vector_store_api_key: str = Field(default="", repr=False)

    # Asked when the first one fails, once a coordinator allows it in Slack
    backup_ai_provider: str = ""
    backup_ai_model: str = ""
    backup_ai_api_key: str = Field(default="", repr=False)
    backup_ai_base_url: str = ""

    data_dir: Path = Path("data")
    plugins_dir: Path = Path("plugins")  # plugins.toml, and a folder with playbooks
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

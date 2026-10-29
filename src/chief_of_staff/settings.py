from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, PrivateAttr, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

MIN_API_KEY_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", populate_by_name=True
    )

    # Database
    database_url: str = "postgresql+asyncpg://chief:chief@localhost:5432/chief_of_staff"
    database_pool_size: int = 5
    database_echo: bool = False

    # LLM
    anthropic_api_key: SecretStr = SecretStr("changeme")
    openai_api_key: SecretStr = SecretStr("changeme")

    # Search
    tavily_api_key: SecretStr = SecretStr("changeme")

    # Fast inference (Groq)
    groq_api_key: SecretStr = SecretStr("")

    # Banking
    fintoc_api_key: SecretStr = SecretStr("changeme")

    # Gmail API (N26 email parser)
    gmail_client_id: str = ""
    gmail_client_secret: SecretStr = SecretStr("")
    gmail_refresh_token: SecretStr = SecretStr("")

    # Least-privilege DSN used only by the finance text-to-SQL service
    # (see infra/scripts/create_finance_readonly_role.sql). When unset, finance questions are
    # disabled; database_url is never used as a fallback.
    finance_query_database_url: SecretStr | None = None

    # JSON file describing external MCP servers whose tools the in-app agents may use
    # (see README: MCP client). Unset = no external tools. `~` is expanded; relative paths
    # (here and in stdio `command`/`args`) resolve against the process working directory.
    mcp_client_config: Path | None = None

    # Interactive API docs (/docs, /redoc, /openapi.json). Off by default: Swagger UI/ReDoc load
    # assets from cdn.jsdelivr.net, so enabling them relaxes the CSP on exactly those paths.
    api_docs_enabled: bool = False

    # Evaluator
    evaluator_model: str = "gpt-5.4"

    # Audio
    audio_storage_path: Path = Path("./data/audio")

    # Transcription (faster-whisper) — fallback if Groq unavailable
    whisper_model: str = "medium"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # TTS (OpenAI)
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"

    # Logging
    log_level: str = "INFO"
    log_format: Literal["console", "json"] = "console"

    # API
    # Loopback by default: expose the API remotely through `tailscale serve`, not by binding wide.
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # API authentication (see apps/api/auth.py). With neither api_key nor
    # auth_tailscale_logins configured, every route except /health is rejected.
    api_key: SecretStr | None = Field(default=None, validation_alias="COS_API_KEY")
    # Tailscale login names (e.g. "me@example.com") allowed via `tailscale serve` identity
    # headers. Comma-separated in the environment; compared case-insensitively.
    auth_tailscale_logins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Extra allowed Origins (e.g. "https://cos.example.ts.net") for ambient-auth unsafe requests.
    auth_allowed_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)

    _api_key_problem: str | None = PrivateAttr(default=None)

    @property
    def api_key_problem(self) -> str | None:
        """Why a configured API key was discarded ("too_short" / "non_ascii"), if it was."""
        return self._api_key_problem

    @field_validator("api_key", mode="before")
    @classmethod
    def _strip_api_key(cls, value: object) -> object:
        # `COS_API_KEY=` (or whitespace only) in .env must mean "not configured".
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if isinstance(value, str):
            value = value.strip()
            return value or None
        return value

    @model_validator(mode="after")
    def _discard_weak_api_key(self) -> Settings:
        # Fail closed: a short or non-ASCII key is treated as unset. ASCII is enforced because
        # HTTP header values are decoded as latin-1, so non-ASCII keys could never match reliably.
        if self.api_key is None:
            return self
        key = self.api_key.get_secret_value()
        problem = None
        if len(key) < MIN_API_KEY_LENGTH:
            problem = "too_short"
        elif not key.isascii():
            problem = "non_ascii"
        if problem:
            self._api_key_problem = problem
            self.api_key = None
        return self

    @field_validator("mcp_client_config", mode="before")
    @classmethod
    def _blank_mcp_config_is_unset(cls, value: object) -> object:
        # `MCP_CLIENT_CONFIG=` in .env must mean "not configured", not Path("").
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, str):
            return Path(value.strip()).expanduser()
        if isinstance(value, Path):
            return value.expanduser()
        return value

    @field_validator("auth_tailscale_logins", "auth_allowed_origins", mode="before")
    @classmethod
    def _split_comma_separated(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.llm_url_security import validate_llm_base_url


BASE_DIR = Path(__file__).resolve().parents[4]
LOG_DIR = BASE_DIR / "logs"


class Settings(BaseSettings):

    # --------------------------------------------------
    # APPLICATION CONFIGURATION
    # --------------------------------------------------

    app_env: str = "development"

    database_url: str

    jwt_secret_key: str

    jwt_algorithm: str = "HS256"

    # --------------------------------------------------
    # NOTIFICATION WORKER CONFIGURATION
    # --------------------------------------------------

    notification_worker_interval_seconds: int = Field(
        default=300,
        gt=0,
    )

    notification_worker_retry_interval_seconds: int = Field(
        default=60,
        gt=0,
    )

    notification_worker_stale_after_seconds: int = Field(
        default=900,
        gt=0,
    )

    notification_worker_log_path: Path = (
        LOG_DIR / "notification_worker.log"
    )

    notification_worker_heartbeat_path: Path = (
        LOG_DIR / "notification_worker.heartbeat"
    )

    notification_worker_lock_path: Path = (
        LOG_DIR / "notification_worker.lock"
    )

    # --------------------------------------------------
    # LLM CONFIGURATION
    # --------------------------------------------------

    llm_enabled: bool = False

    llm_allow_local_http: bool = False

    llm_provider: Literal["openai_compatible"] = (
        "openai_compatible"
    )

    llm_api_key: Optional[SecretStr] = None

    llm_base_url: Optional[str] = None

    llm_model: Optional[str] = None

    llm_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=300,
    )

    llm_temperature: float = Field(
        default=0.3,
        ge=0,
        le=2,
    )

    llm_max_output_tokens: int = Field(
        default=512,
        ge=1,
        le=32768,
    )

    # --------------------------------------------------
    # LLM CONFIGURATION VALIDATION
    # --------------------------------------------------

    @model_validator(mode="after")
    def validate_llm_configuration(self):
        """
        Validate required settings when LLM is enabled.

        HTTPS is required by default. Local HTTP is
        permitted only when explicitly enabled and
        restricted to literal loopback addresses.
        """

        if not self.llm_enabled:
            return self

        if (
            self.llm_api_key is None
            or not self.llm_api_key.get_secret_value().strip()
        ):
            raise ValueError(
                "LLM API key is required when LLM is enabled"
            )

        if (
            self.llm_base_url is None
            or not self.llm_base_url.strip()
        ):
            raise ValueError(
                "LLM base URL is required when LLM is enabled"
            )

        if (
            self.llm_model is None
            or not self.llm_model.strip()
        ):
            raise ValueError(
                "LLM model is required when LLM is enabled"
            )

        self.llm_base_url = validate_llm_base_url(
            self.llm_base_url,
            allow_local_http=self.llm_allow_local_http,
        )

        self.llm_model = self.llm_model.strip()

        return self

    # --------------------------------------------------
    # ENVIRONMENT CONFIGURATION
    # --------------------------------------------------

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        extra="ignore",
    )


settings = Settings()

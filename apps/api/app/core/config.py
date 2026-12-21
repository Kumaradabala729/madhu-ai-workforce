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

    jwt_algorithm: Literal["HS256"] = "HS256"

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
    # CUSTOMER RETENTION WORKER CONFIGURATION
    # --------------------------------------------------

    customer_voice_api_enabled: bool = False

    customer_confirmation_session_rate_limit: int = Field(
        default=10,
        ge=1,
        le=10000,
    )

    customer_confirmation_organization_rate_limit: int = Field(
        default=60,
        ge=1,
        le=10000,
    )

    customer_confirmation_db_lock_timeout_ms: int = Field(
        default=2000,
        ge=100,
        le=10000,
    )

    customer_confirmation_db_statement_timeout_ms: int = Field(
        default=5000,
        ge=1000,
        le=30000,
    )


    customer_voice_session_rate_limit: int = Field(
        default=6,
        ge=1,
        le=10000,
    )

    customer_voice_organization_rate_limit: int = Field(
        default=30,
        ge=1,
        le=10000,
    )

    customer_voice_upload_timeout_seconds: int = Field(
        default=30,
        ge=1,
        le=120,
    )

    customer_voice_db_lock_timeout_ms: int = Field(
        default=2000,
        ge=100,
        le=10000,
    )

    customer_voice_db_statement_timeout_ms: int = Field(
        default=5000,
        ge=1000,
        le=30000,
    )

    customer_retention_worker_enabled: bool = False

    customer_retention_worker_interval_seconds: int = Field(
        default=900,
        ge=1,
        le=86400,
    )

    customer_retention_worker_retry_interval_seconds: int = Field(
        default=60,
        ge=1,
        le=86400,
    )

    customer_retention_worker_log_path: Path = (
        LOG_DIR / "customer_retention_worker.log"
    )

    customer_retention_worker_heartbeat_path: Path = (
        LOG_DIR / "customer_retention_worker.heartbeat"
    )

    customer_retention_worker_lock_path: Path = (
        LOG_DIR / "customer_retention_worker.lock"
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
    # VOICE AI CONFIGURATION
    # --------------------------------------------------

    voice_enabled: bool = False

    voice_stt_enabled: bool = False

    voice_tts_enabled: bool = False

    voice_stt_provider: Literal[
        "faster_whisper",
        "indicconformer",
        "multilingual",
    ] = "faster_whisper"

    voice_stt_model: Literal[
        "tiny",
        "base",
        "small",
        "medium",
        "large-v3",
        "indicconformer-int8",
        "multilingual-v1",
    ] = "base"

    voice_stt_device: Literal[
        "cpu",
        "cuda",
    ] = "cpu"

    voice_stt_compute_type: Literal[
        "int8",
        "float16",
        "float32",
    ] = "int8"

    voice_default_language: Literal[
        "en",
        "te",
        "hi",
    ] = "en"

    voice_max_audio_bytes: int = Field(
        default=5 * 1024 * 1024,
        ge=1024,
        le=25 * 1024 * 1024,
    )

    voice_max_audio_duration_seconds: int = Field(
        default=60,
        ge=1,
        le=300,
    )

    voice_sample_rate: Literal[
        8000,
        16000,
        24000,
        44100,
        48000,
    ] = 16000

    voice_stt_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        le=300,
    )

    voice_tts_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        le=300,
    )

    voice_tts_max_text_length: int = Field(
        default=2000,
        ge=1,
        le=10000,
    )

    voice_tts_speaking_rate: float = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
    )

    voice_stt_cpu_threads: int = Field(
        default=2,
        ge=1,
        le=32,
    )

    voice_max_concurrent_requests: int = Field(
        default=1,
        ge=1,
        le=16,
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
    # VOICE AI CONFIGURATION VALIDATION
    # --------------------------------------------------

    @model_validator(mode="after")
    def validate_voice_configuration(self):
        """
        Validate voice feature dependencies and
        supported speech processing configurations.

        Voice processing remains disabled by default.
        """

        if not self.voice_enabled:

            if (
                self.voice_stt_enabled
                or self.voice_tts_enabled
            ):

                raise ValueError(
                    "Voice AI must be enabled before "
                    "enabling speech-to-text or "
                    "text-to-speech"
                )

        if (
            self.voice_stt_device == "cpu"
            and self.voice_stt_compute_type == "float16"
        ):

            raise ValueError(
                "Float16 speech processing is not "
                "supported by the CPU configuration"
            )

        if self.voice_stt_provider in (
            "indicconformer",
            "multilingual",
        ):
            expected_model = (
                "indicconformer-int8"
                if self.voice_stt_provider == "indicconformer"
                else "multilingual-v1"
            )

            if self.voice_stt_model != expected_model:
                raise ValueError(
                    "Incompatible speech recognition model"
                )

            if (
                self.voice_stt_device != "cpu"
                or self.voice_stt_compute_type != "int8"
                or self.voice_max_concurrent_requests != 1
                or self.voice_sample_rate != 16000
            ):
                raise ValueError(
                    "Unsupported multilingual STT configuration"
                )

        elif self.voice_stt_model in (
            "indicconformer-int8",
            "multilingual-v1",
        ):
            raise ValueError(
                "Incompatible speech recognition model"
            )

        return self
    # --------------------------------------------------
    # ENVIRONMENT CONFIGURATION
    # --------------------------------------------------

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        extra="ignore",
    )


settings = Settings()

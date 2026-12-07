
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[4]
LOG_DIR = BASE_DIR / "logs"


class Settings(BaseSettings):
    app_env: str = "development"
    database_url: str

    jwt_secret_key: str
    jwt_algorithm: str = "HS256"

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
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        extra="ignore",
    )


settings = Settings()

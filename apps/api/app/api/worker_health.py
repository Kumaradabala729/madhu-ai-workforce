from fastapi import APIRouter, Depends

from app.core.config import settings
from app.core.platform_security import require_platform_operator
from app.services.notification_worker_diagnostics import (
    get_worker_diagnostics,
)
from app.services.notification_worker_health import get_worker_health

router = APIRouter(prefix="/api/worker", tags=["Worker Health"])


@router.get("/health")
def get_notification_worker_health(
    current_user=Depends(require_platform_operator),
):
    """Return notification worker heartbeat health for administrators."""
    return get_worker_health(settings.notification_worker_heartbeat_path)


@router.get("/diagnostics")
def get_notification_worker_diagnostics(
    current_user=Depends(require_platform_operator),
):
    """Return notification worker configuration and file diagnostics."""
    return get_worker_diagnostics(
        heartbeat_path=settings.notification_worker_heartbeat_path,
        log_path=settings.notification_worker_log_path,
        interval_seconds=settings.notification_worker_interval_seconds,
        stale_after_seconds=settings.notification_worker_stale_after_seconds,
    )
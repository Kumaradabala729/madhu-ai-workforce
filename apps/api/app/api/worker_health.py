from fastapi import APIRouter, Depends

from app.core.config import settings
from app.core.security import require_admin
from app.services.notification_worker_health import get_worker_health


router = APIRouter(
    prefix="/api/worker",
    tags=["Worker Health"],
)


@router.get("/health")
def get_notification_worker_health(
    current_user=Depends(require_admin),
):
    """Return notification worker health for administrators."""
    return get_worker_health(
        settings.notification_worker_heartbeat_path,
    )

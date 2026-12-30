from fastapi.exceptions import RequestValidationError

from app.core.customer_http_security import (
    customer_validation_exception_handler,
)

from fastapi import Depends
from app.core.platform_security import require_platform_operator


from fastapi import FastAPI
from app.api.worker_health import router as worker_health_router
from sqlalchemy import text
from app.api.invitations import router as invitations_router
from app.api.execution_analytics import router as execution_analytics_router
from app.api.auth import router as auth_router
from app.api.users import router as users_router
from app.db.session import engine
from app.api.organizations import router as organizations_router
from app.api.ai_employee_executions import router as ai_employee_executions_router
from app.api.conversations import router as conversations_router
from app.api.customer_sessions import router as customer_sessions_router
from app.api.members import router as members_router
from app.api.ai_employees import router as ai_employees_router
from app.api.leads import router as leads_router
from app.api.workspace import router as workspace_router
from app.api.follow_ups import router as follow_ups_router
from app.api.notifications import router as notifications_router
from app.api.knowledge_base import router as knowledge_base_router
from app.api.ai_actions import router as ai_actions_router
app = FastAPI(
    title="MADHU API",
    version="1.0.0",
)


app.include_router(auth_router)
app.include_router(users_router)
app.include_router(organizations_router)
app.include_router(members_router)
app.include_router(invitations_router)
app.include_router(ai_employees_router)
app.include_router(ai_employee_executions_router)
app.include_router(execution_analytics_router)
app.include_router(conversations_router)
app.include_router(customer_sessions_router)

from app.api import customer_language_confirmations
app.include_router(customer_language_confirmations.router)
from app.api import customer_voice
app.include_router(customer_voice.router)
app.include_router(leads_router)
app.include_router(workspace_router)
app.include_router(follow_ups_router)
app.include_router(notifications_router)
app.include_router(worker_health_router)
app.include_router(knowledge_base_router)
app.include_router(ai_actions_router)
@app.get("/")
def root():
    return {
        "message": "MADHU API is running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


@app.get("/api/test")
def test_api():
    return {
        "message": "MADHU API connection successful",
    }


@app.get(
    "/api/db-test",
    dependencies=[Depends(require_platform_operator)],
)
def database_test():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return {
        "message": "Database connection successful",
    }


app.add_exception_handler(
    RequestValidationError,
    customer_validation_exception_handler,
)

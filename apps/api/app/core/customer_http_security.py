
"""Privacy-safe framework validation for customer endpoints."""

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import (
    request_validation_exception_handler,
)
from fastapi.responses import JSONResponse


CUSTOMER_ENDPOINTS = frozenset({
    "customer-voice",
    "customer-session",
    "customer-sessions",
    "customer-language-confirmations",
})


def is_customer_endpoint(request: Request) -> bool:

    route = request.scope.get("route")

    path = getattr(route, "path", None)

    if type(path) is not str:

        return False

    if not path.startswith("/api/organizations/"):

        return False

    return any(
        segment in CUSTOMER_ENDPOINTS
        for segment in path.split("/")
    )


async def customer_validation_exception_handler(
    request: Request,
    error: RequestValidationError,
):

    if not is_customer_endpoint(request):

        return await request_validation_exception_handler(
            request,
            error,
        )

    return JSONResponse(
        status_code=422,
        content={
            "detail": "Invalid customer request.",
        },
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
        },
    )

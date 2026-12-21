"""Fail-closed platform authorization boundary."""

from fastapi import HTTPException


def require_platform_operator():
    """
    Platform HTTP authorization remains unavailable until
    dedicated operator identity verification is implemented.

    Tenant administrator credentials must never grant
    platform-level permissions.
    """

    raise HTTPException(
        status_code=403,
        detail="Platform access unavailable.",
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
        },
    )

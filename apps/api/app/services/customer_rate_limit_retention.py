"""Bounded retention of expired voice admission counters."""

from datetime import datetime
from uuid import UUID

from sqlalchemy import delete, func, select, tuple_

from app.models.customer_voice_rate_limit import (
    CustomerVoiceRateLimit,
    RATE_SCOPES,
)

from app.services.customer_retention_service import (
    CustomerRetentionError,
)


MAX_COUNTER_BATCH = 100


def cleanup_expired_rate_limits(
    db,
    *,
    batch_size: int = MAX_COUNTER_BATCH,
) -> int:

    if (
        type(batch_size) is not int
        or not 1 <= batch_size <= MAX_COUNTER_BATCH
    ):

        raise CustomerRetentionError()

    model = CustomerVoiceRateLimit

    try:

        now = db.execute(
            select(func.clock_timestamp())
        ).scalar_one()

        if (
            type(now) is not datetime
            or now.tzinfo is None
            or now.utcoffset() is None
        ):

            raise CustomerRetentionError()

        statement = (
            select(
                model.scope,
                model.scope_id,
                model.window_start,
            )
            .where(model.expires_at <= now)
            .order_by(
                model.expires_at,
                model.scope,
                model.scope_id,
                model.window_start,
            )
            .limit(batch_size)
            .with_for_update(
                of=model,
                skip_locked=True,
            )
        )

        keys = [
            tuple(row)
            for row in db.execute(statement).all()
        ]

        if len(keys) > batch_size:

            raise CustomerRetentionError()

        for key in keys:

            if (
                len(key) != 3
                or type(key[0]) is not str
                or key[0] not in RATE_SCOPES
                or type(key[1]) is not UUID
                or type(key[2]) is not int
                or key[2] < 0
            ):

                raise CustomerRetentionError()

        if len(set(keys)) != len(keys):

            raise CustomerRetentionError()

        if not keys:

            return 0

        deletion = (
            delete(model)
            .where(
                tuple_(
                    model.scope,
                    model.scope_id,
                    model.window_start,
                ).in_(keys),
                model.expires_at <= now,
            )
            .returning(
                model.scope,
                model.scope_id,
                model.window_start,
            )
            .execution_options(
                synchronize_session=False,
            )
        )

        deleted = [
            tuple(row)
            for row in db.execute(deletion).all()
        ]

        if (
            len(set(deleted)) != len(deleted)
            or not set(deleted).issubset(set(keys))
        ):

            raise CustomerRetentionError()

        db.flush()

        return len(deleted)

    except CustomerRetentionError:

        raise

    except Exception:

        raise CustomerRetentionError() from None

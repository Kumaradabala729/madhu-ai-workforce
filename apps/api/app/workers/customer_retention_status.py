"""Local operator-only retention diagnostics."""

import json

from app.services.customer_retention_diagnostics import (
    get_customer_retention_diagnostics,
)


def main() -> int:

    try:

        result = get_customer_retention_diagnostics()

        print(
            json.dumps(
                result,
                ensure_ascii=True,
                indent=2,
                allow_nan=False,
            )
        )

        return 0

    except Exception:

        print(
            json.dumps({
                "status": "unavailable",
                "message": "Retention diagnostics unavailable.",
            })
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())

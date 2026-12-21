"""Trusted interactive organization provisioning."""

import sys
import warnings

from getpass import getpass, GetPassWarning

from app.schemas.organization_onboarding import (
    OrganizationOnboardingRequest,
)

from app.services.organization_onboarding import (
    create_organization_with_owner,
    OrganizationOnboardingConflictError,
)


def main() -> int:

    try:

        if not sys.stdin.isatty() or not sys.stderr.isatty():

            print("Interactive terminal required.")
            return 1

        print("MADHU trusted organization provisioning")
        print("This operation creates a new organization.")
        print("Existing organizations cannot be selected.")

        organization_name = input(
            "Organization name: "
        )

        organization_slug = input(
            "Organization slug: "
        )

        owner_name = input(
            "Administrator name: "
        )

        owner_email = input(
            "Administrator email: "
        )

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                GetPassWarning,
            )

            password = getpass("Administrator password: ")

            confirmation = getpass("Confirm password: ")

        if password != confirmation:

            print("Passwords do not match.")
            return 1

        request = OrganizationOnboardingRequest(
            organization_name=organization_name,
            organization_slug=organization_slug,
            owner_name=owner_name,
            owner_email=owner_email,
            password=password,
        )

        del password
        del confirmation

        approval = input(
            "Type CREATE to provision this organization: "
        )

        if approval != "CREATE":

            print("Provisioning cancelled.")
            return 1

        result = create_organization_with_owner(request)

        print("Organization provisioned successfully.")
        print(f"Organization ID: {result.organization_id}")
        print(f"Administrator ID: {result.owner_id}")

        return 0

    except OrganizationOnboardingConflictError:

        print("Provisioning conflict. Review existing records.")
        return 1

    except (KeyboardInterrupt, EOFError):

        print("Provisioning interrupted.")
        return 1

    except Exception:

        print("Provisioning unavailable.")
        print("Verify database state before retrying.")
        return 1


if __name__ == "__main__":

    raise SystemExit(main())

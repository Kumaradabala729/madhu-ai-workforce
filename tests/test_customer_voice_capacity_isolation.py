import pytest

from app.services.customer_voice_capacity import (
    CustomerVoiceCapacity,
    CustomerVoiceCapacityError,
    customer_voice_capacity,
    customer_voice_admission_capacity,
)


@pytest.mark.parametrize(
    "limit",
    [0, -1, 17, True, False, "2", None, 1.5],
)
def test_invalid_capacity_rejected(limit):

    with pytest.raises(ValueError):

        CustomerVoiceCapacity(limit=limit)


def test_two_admission_slots():

    capacity = CustomerVoiceCapacity(limit=2)

    with capacity.acquire():

        with capacity.acquire():

            with pytest.raises(CustomerVoiceCapacityError):

                with capacity.acquire():

                    pytest.fail("Third admission permitted")


def test_admission_and_voice_capacity_are_independent():

    with customer_voice_admission_capacity.acquire():

        with customer_voice_admission_capacity.acquire():

            with customer_voice_capacity.acquire():

                with pytest.raises(CustomerVoiceCapacityError):

                    with customer_voice_capacity.acquire():

                        pytest.fail("Second voice request permitted")


def test_voice_capacity_does_not_block_authentication():

    with customer_voice_capacity.acquire():

        with customer_voice_admission_capacity.acquire():

            with customer_voice_admission_capacity.acquire():

                pass


def test_capacity_released_after_exception():

    capacity = CustomerVoiceCapacity(limit=2)

    with pytest.raises(RuntimeError):

        with capacity.acquire():

            raise RuntimeError("Test failure")

    with capacity.acquire():

        with capacity.acquire():

            pass

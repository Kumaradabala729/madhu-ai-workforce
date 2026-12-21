
import pytest

from app.schemas.voice import AudioMetadata, STTResponse

from app.services.conversation_language_service import (
    ConversationLanguageValidationError,
)

from app.services.voice_language_persistence_policy import (
    resolve_language_persistence,
)


def make_response(**changes):

    values = {
        "text": "Course fee information",
        "language": "en",
        "language_source": "automatic",
        "language_probability": 0.95,
        "speech_samples": 32000,
        "provider": "multilingual",
        "model": "multilingual-v1",
        "audio_metadata": AudioMetadata(
            size_bytes=64044,
            duration_seconds=2.0,
            sample_rate=16000,
            channels=1,
            sample_width_bytes=2,
            frame_count=32000,
        ),
        "processing_seconds": 0.1,
    }

    values.update(changes)

    return STTResponse(**values)


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_initial_automatic_language(language):

    decision = resolve_language_persistence(
        existing_language=None,
        response=make_response(language=language),
    )

    assert decision.action == "persist"
    assert decision.language == language


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_existing_language_preserved(language):

    decision = resolve_language_persistence(
        existing_language=language,
        response=make_response(language=language),
    )

    assert decision.action == "preserve"


@pytest.mark.parametrize(
    "existing,detected",
    [
        ("en", "te"),
        ("en", "hi"),
        ("te", "en"),
        ("te", "hi"),
        ("hi", "en"),
        ("hi", "te"),
    ],
)
def test_language_change_requires_confirmation(
    existing,
    detected,
):

    decision = resolve_language_persistence(
        existing_language=existing,
        response=make_response(language=detected),
    )

    assert decision.action == "confirm"
    assert decision.language == detected


@pytest.mark.parametrize(
    "samples,action",
    [
        (4000, "confirm"),
        (16000, "confirm"),
        (24000, "confirm"),
        (24001, "persist"),
        (32000, "persist"),
    ],
)
def test_short_speech_boundary(samples, action):

    decision = resolve_language_persistence(
        existing_language=None,
        response=make_response(speech_samples=samples),
    )

    assert decision.action == action


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_conversation_language_preserved(language):

    decision = resolve_language_persistence(
        existing_language=language,
        response=make_response(
            language=language,
            language_source="conversation",
            language_probability=None,
            speech_samples=8000,
        ),
    )

    assert decision.action == "preserve"


@pytest.mark.parametrize(
    "existing,action",
    [
        (None, "confirm"),
        ("en", "preserve"),
        ("te", "confirm"),
        ("hi", "confirm"),
    ],
)
def test_explicit_result_not_automatic_update(
    existing,
    action,
):

    decision = resolve_language_persistence(
        existing_language=existing,
        response=make_response(
            language_source="explicit",
            language_probability=None,
        ),
    )

    assert decision.action == action


@pytest.mark.parametrize(
    "changes",
    [
        {"language_probability": None},
        {"language_probability": 0.749},
        {"language_probability": 0.0},
        {"language_source": None},
        {"speech_samples": None},
        {"speech_samples": 3999},
        {"speech_samples": 32001},
        {"provider": "faster_whisper"},
        {"model": "base"},
        {"language_source": "explicit"},
        {"language_source": "conversation"},
    ],
)
def test_invalid_provenance(changes):

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        resolve_language_persistence(
            existing_language=None,
            response=make_response(**changes),
        )


@pytest.mark.parametrize(
    "existing",
    ["fr", "EN", "", True, 1, []],
)
def test_invalid_existing_language(existing):

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        resolve_language_persistence(
            existing_language=existing,
            response=make_response(),
        )


@pytest.mark.parametrize("existing", [None, "te", "hi"])
def test_forged_conversation_language(existing):

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        resolve_language_persistence(
            existing_language=existing,
            response=make_response(
                language_source="conversation",
                language_probability=None,
                speech_samples=8000,
            ),
        )


def test_long_conversation_hint_rejected():

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        resolve_language_persistence(
            existing_language="en",
            response=make_response(
                language_source="conversation",
                language_probability=None,
                speech_samples=24001,
            ),
        )


def test_invalid_response_type():

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        resolve_language_persistence(
            existing_language=None,
            response={},
        )


def test_minimum_confidence_accepted():

    decision = resolve_language_persistence(
        existing_language=None,
        response=make_response(
            language_probability=0.75,
        ),
    )

    assert decision.action == "persist"

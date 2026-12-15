
"""
Permanent regression tests for Unicode-aware
speech transcription content validation.

Verifies multilingual text acceptance, non-meaningful
content rejection, strict input types and safe errors.

No actual speech engine, database or network access
is required.
"""

import traceback
import unicodedata

import pytest

from app.core.config import settings

from app.core.voice_exceptions import (
    VoiceNoSpeechError,
    VoiceResponseError,
)

from app.services.voice_text_validation import (
    has_meaningful_speech_text,
    validate_meaningful_speech_text,
)

from app.services.voice_runtime import (
    voice_runtime,
)

from app.services.voice_deadline_context import (
    voice_deadline_context,
)


# --------------------------------------------------
# TEST CONSTANTS
# --------------------------------------------------


INVALID_CONTENT = (
    "",
    " ",
    "     ",
    "\t",
    "\n",
    "\r",
    "\t\n\r",
    "\u06d4",
    ".",
    "...",
    "!",
    "?",
    "!!!???",
    ",;:",
    "\u0964",
    "\u0965",
    "\u0964\u0965",
    "\u2026",
    "\u2014",
    "\u2013",
    "\u201c\u201d",
    "\u3002",
    "\uff01\uff1f",
    "\u200b",
    "\u200c",
    "\u200d",
    "\ufeff",
    "\u2060",
    "\u200e",
    "\u200f",
    "\u202e",
    "\u200b\u200d\ufeff",
    "\u00a0",
    "\u2003",
    "\u0301",
    "\u0300\u0301",
    "\u0c3e",
    "\u0c4d",
    "\u093e",
    "\u094d",
    "\U0001f600",
    "\U0001f525",
    "\U0001f600\U0001f525",
    "\u2764\ufe0f",
    "\U0001f44d\U0001f3fd",
    "$",
    "\u20b9",
    "$\u20b9\u20ac",
    "+=-",
    "\u221e",
    "\x00",
    "\x01",
    "\x7f",
    "\x00\x01\x7f",
    " !\u200b\u06d4 ",
    "\u0301\u200d\u2026",
    "\u2026\U0001f600",
)


VALID_CONTENT = (
    "A",
    "a",
    "Z",
    "Hello",
    "Hello!",
    "Welcome to MADHU.",
    " Hello ",
    "Hello...",
    "Hello???",
    "Hello\nWorld",
    "Hello\tWorld",
    "A\u200b",
    "A\u200d",
    "\ufeffA",
    "\u00e9",
    "caf\u00e9",
    "e\u0301",
    "12345",
    "0",
    "-123",
    "3.14",
    "100%",
    "\u20b9500",
    "$100",
    "Hello \U0001f600",
    "A\u06d4",
    "\u0c05",
    "\u0c15",
    "\u0c15\u0c3e",
    "\u0c28\u0c2e\u0c38\u0c4d"
    "\u0c15\u0c3e\u0c30\u0c02",
    "\u0c67\u0c68\u0c69",
    "\u0905",
    "\u0915",
    "\u0915\u093e",
    "\u0928\u092e\u0938\u094d"
    "\u0915\u093e\u0930",
    "\u0967\u0968\u0969",
    "\u0661\u0662\u0663",
    "\uff11\uff12\uff13",
    "\u2163",
    "\u00b2",
    "\u00bd",
    "\u4f60\u597d",
    "\u3053\u3093\u306b\u3061\u306f",
    "\ud55c\uad6d\uc5b4",
    "\u0627\u0644\u0633\u0644\u0627\u0645",
    "\u041f\u0440\u0438\u0432\u0435\u0442",
    "Hello \u0c05 \u0905",
    "\u0c05 123!",
    "\u0905 123!",
    "\u06d4 Hello \u0964",
)


class CustomString(str):
    """String subclass used for strict type testing."""


INVALID_TYPES = (
    None,
    True,
    False,
    0,
    123,
    1.5,
    float("nan"),
    float("inf"),
    b"Hello",
    bytearray(b"Hello"),
    [],
    ["Hello"],
    {},
    {"text": "Hello"},
    (),
    ("Hello",),
    set(),
    object(),
    CustomString("Hello"),
)


# --------------------------------------------------
# RUNTIME SAFETY FIXTURE
# --------------------------------------------------


def assert_runtime_idle():

    assert not voice_runtime.is_busy

    assert voice_runtime.active_count == 0

    assert not voice_runtime.owned_by_current_thread

    assert not voice_deadline_context.is_active

    assert voice_deadline_context.current is None


@pytest.fixture(autouse=True)
def verify_runtime_isolation():

    assert_runtime_idle()

    yield

    assert_runtime_idle()


# --------------------------------------------------
# NON-MEANINGFUL CONTENT REJECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    INVALID_CONTENT,
)
def test_non_meaningful_content_returns_false(text):

    result = has_meaningful_speech_text(text)

    assert result is False


@pytest.mark.parametrize(
    "text",
    INVALID_CONTENT,
)
def test_non_meaningful_content_raises_no_speech(text):

    with pytest.raises(
        VoiceNoSpeechError,
    ) as captured:

        validate_meaningful_speech_text(text)

    assert type(captured.value) is VoiceNoSpeechError

    assert (
        captured.value.error_code
        == "voice_no_speech"
    )

    assert (
        str(captured.value)
        == VoiceNoSpeechError.default_message
    )


# --------------------------------------------------
# MULTILINGUAL CONTENT ACCEPTANCE
# --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    VALID_CONTENT,
)
def test_meaningful_content_returns_true(text):

    result = has_meaningful_speech_text(text)

    assert result is True


@pytest.mark.parametrize(
    "text",
    VALID_CONTENT,
)
def test_meaningful_content_validation_succeeds(text):

    result = validate_meaningful_speech_text(text)

    assert result is None


# --------------------------------------------------
# STRICT INPUT TYPE VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "value",
    INVALID_TYPES,
)
def test_invalid_input_type_returns_false(value):

    result = has_meaningful_speech_text(value)

    assert result is False


@pytest.mark.parametrize(
    "value",
    INVALID_TYPES,
)
def test_invalid_input_type_raises_response_error(value):

    with pytest.raises(
        VoiceResponseError,
    ) as captured:

        validate_meaningful_speech_text(value)

    assert type(captured.value) is VoiceResponseError

    assert (
        captured.value.error_code
        == "voice_response_error"
    )

    assert (
        str(captured.value)
        == VoiceResponseError.default_message
    )


# --------------------------------------------------
# UNICODE CATEGORY COVERAGE
# --------------------------------------------------


@pytest.mark.parametrize(
    "character,expected_category",
    (
        ("A", "Lu"),
        ("a", "Ll"),
        ("\u01c5", "Lt"),
        ("\u02b0", "Lm"),
        ("\u0c05", "Lo"),
        ("1", "Nd"),
        ("\u2163", "Nl"),
        ("\u00b2", "No"),
    ),
)
def test_all_letter_and_number_categories_accepted(
    character,
    expected_category,
):

    assert (
        unicodedata.category(character)
        == expected_category
    )

    assert (
        has_meaningful_speech_text(character)
        is True
    )

    assert (
        validate_meaningful_speech_text(character)
        is None
    )


@pytest.mark.parametrize(
    "character,expected_category",
    (
        ("_", "Pc"),
        ("-", "Pd"),
        ("(", "Ps"),
        (")", "Pe"),
        ("\u201c", "Pi"),
        ("\u201d", "Pf"),
        ("\u06d4", "Po"),
        ("+", "Sm"),
        ("$", "Sc"),
        ("^", "Sk"),
        ("\U0001f600", "So"),
        ("\u0301", "Mn"),
        ("\u093e", "Mc"),
        ("\u20dd", "Me"),
        (" ", "Zs"),
        ("\u2028", "Zl"),
        ("\u2029", "Zp"),
        ("\x00", "Cc"),
        ("\u200b", "Cf"),
        ("\ue000", "Co"),
        ("\ud800", "Cs"),
        ("\u0378", "Cn"),
    ),
)
def test_non_letter_number_categories_rejected(
    character,
    expected_category,
):

    assert (
        unicodedata.category(character)
        == expected_category
    )

    assert (
        has_meaningful_speech_text(character)
        is False
    )

    with pytest.raises(VoiceNoSpeechError):

        validate_meaningful_speech_text(character)


# --------------------------------------------------
# ORIGINAL CONTENT PRESERVATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    (
        "  Hello!  ",
        "Hello\nWorld",
        "e\u0301",
        "\u0c15\u0c3e",
        "\u0915\u093e",
        "Hello \U0001f600",
        "\ufeffHello",
        "Hello\u200d",
        "\u06d4 Hello \u0964",
    ),
)
def test_validation_preserves_original_content(text):

    original_codepoints = tuple(
        ord(character)
        for character in text
    )

    original_bytes = text.encode("utf-8")

    assert (
        validate_meaningful_speech_text(text)
        is None
    )

    assert (
        tuple(
            ord(character)
            for character in text
        )
        == original_codepoints
    )

    assert text.encode("utf-8") == original_bytes


# --------------------------------------------------
# LONG CONTENT AND BOUNDARY CASES
# --------------------------------------------------


@pytest.mark.parametrize(
    "length",
    (1, 10, 100, 1000, 2000, 20000),
)
def test_long_punctuation_only_content_rejected(length):

    text = "." * length

    assert has_meaningful_speech_text(text) is False

    with pytest.raises(VoiceNoSpeechError):

        validate_meaningful_speech_text(text)


@pytest.mark.parametrize(
    "length",
    (1, 10, 100, 1000, 2000, 20000),
)
def test_meaningful_character_at_end_accepted(length):

    text = "." * (length - 1) + "A"

    assert has_meaningful_speech_text(text) is True

    assert validate_meaningful_speech_text(text) is None


@pytest.mark.parametrize(
    "length",
    (1, 10, 100, 1000, 2000, 20000),
)
def test_meaningful_character_at_start_accepted(length):

    text = "A" + "." * (length - 1)

    assert has_meaningful_speech_text(text) is True

    assert validate_meaningful_speech_text(text) is None


# --------------------------------------------------
# EXACT OBSERVED WHISPER DEFECT
# --------------------------------------------------


def test_observed_whisper_punctuation_defect():

    transcription = "\u06d4"

    assert transcription.strip()

    assert (
        has_meaningful_speech_text(transcription)
        is False
    )

    with pytest.raises(
        VoiceNoSpeechError,
    ) as captured:

        validate_meaningful_speech_text(
            transcription,
        )

    assert type(captured.value) is VoiceNoSpeechError


def test_repeated_whisper_punctuation_defect():

    for _ in range(50):

        with pytest.raises(VoiceNoSpeechError):

            validate_meaningful_speech_text(
                "\u06d4",
            )


# --------------------------------------------------
# ERROR PRIVACY
# --------------------------------------------------


def test_invalid_type_does_not_expose_private_content():

    private_marker = "PRIVATE_TRANSCRIPTION_CONTENT"

    invalid_value = {
        "text": private_marker,
    }

    with pytest.raises(
        VoiceResponseError,
    ) as captured:

        validate_meaningful_speech_text(
            invalid_value,
        )

    formatted_error = "".join(
        traceback.format_exception(
            type(captured.value),
            captured.value,
            captured.value.__traceback__,
        )
    )

    assert private_marker not in str(captured.value)

    assert private_marker not in formatted_error


def test_invalid_type_does_not_call_string_conversion():

    class UnsafeValue:

        def __str__(self):

            raise AssertionError(
                "String conversion must not be called."
            )

        def __repr__(self):

            raise AssertionError(
                "Representation must not be called."
            )

    value = UnsafeValue()

    assert has_meaningful_speech_text(value) is False

    with pytest.raises(VoiceResponseError):

        validate_meaningful_speech_text(value)


def test_no_speech_error_does_not_include_raw_content():

    text = "\u06d4" * 100

    with pytest.raises(
        VoiceNoSpeechError,
    ) as captured:

        validate_meaningful_speech_text(text)

    assert text not in str(captured.value)

    assert (
        str(captured.value)
        == VoiceNoSpeechError.default_message
    )


# --------------------------------------------------
# RECOVERY AND REPEATED EXECUTION
# --------------------------------------------------


def test_valid_content_after_no_speech_failure():

    with pytest.raises(VoiceNoSpeechError):

        validate_meaningful_speech_text("...")

    assert (
        validate_meaningful_speech_text("Hello!")
        is None
    )


def test_valid_content_after_invalid_type_failure():

    with pytest.raises(VoiceResponseError):

        validate_meaningful_speech_text(None)

    assert (
        validate_meaningful_speech_text("Hello!")
        is None
    )


def test_repeated_mixed_validation():

    for _ in range(50):

        assert (
            validate_meaningful_speech_text("Hello")
            is None
        )

        with pytest.raises(VoiceNoSpeechError):

            validate_meaningful_speech_text("...")

        with pytest.raises(VoiceResponseError):

            validate_meaningful_speech_text(None)

        assert (
            validate_meaningful_speech_text("\u0c05")
            is None
        )

        assert (
            validate_meaningful_speech_text("\u0905")
            is None
        )


# --------------------------------------------------
# VALIDATION LIMITATIONS
# --------------------------------------------------


def test_content_validation_does_not_enforce_script():

    # Script correctness and recognition accuracy
    # are separate from meaningful content validation.

    assert (
        validate_meaningful_speech_text(
            "\u0627\u0644\u0633\u0644\u0627\u0645"
        )
        is None
    )


def test_content_validation_is_not_length_validation():

    # Maximum transcription length is enforced by
    # the existing provider and response schema.

    text = "A" * 20001

    assert (
        validate_meaningful_speech_text(text)
        is None
    )


# --------------------------------------------------
# GLOBAL FEATURE SAFETY
# --------------------------------------------------


def test_global_ai_features_remain_disabled():

    assert settings.voice_enabled is False

    assert settings.voice_stt_enabled is False

    assert settings.voice_tts_enabled is False

    assert settings.llm_enabled is False

    validate_meaningful_speech_text("Hello")

    assert settings.voice_enabled is False

    assert settings.voice_stt_enabled is False

    assert settings.voice_tts_enabled is False

    assert settings.llm_enabled is False

    assert_runtime_idle()

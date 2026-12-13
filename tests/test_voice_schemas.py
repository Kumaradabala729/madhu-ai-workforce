
import io
import wave

import pytest

from pydantic import ValidationError

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTSegment,
    STTResponse,
    TTSRequest,
    TTSResponse,
    MAX_AUDIO_BYTES,
    MAX_TRANSCRIPTION_LENGTH,
    MAX_TTS_TEXT_LENGTH,
    MAX_SEGMENTS,
    MAX_SEGMENT_TEXT_LENGTH,
    MAX_PROVIDER_LENGTH,
    MAX_MODEL_LENGTH,
    MAX_VOICE_NAME_LENGTH,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_audio(
    sample_rate=16000,
    channels=1,
    sample_width=2,
    frame_count=16000,
):
    """Create synthetic PCM WAV audio."""

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(channels)
        audio.setsampwidth(sample_width)
        audio.setframerate(sample_rate)

        audio.writeframes(
            b"\x00"
            * frame_count
            * channels
            * sample_width
        )

    return buffer.getvalue()


def make_metadata(**overrides):

    values = {
        "size_bytes": 32044,
        "duration_seconds": 1.0,
        "sample_rate": 16000,
        "channels": 1,
        "sample_width_bytes": 2,
        "frame_count": 16000,
    }

    values.update(overrides)

    return AudioMetadata(**values)


def make_stt_request(**overrides):

    values = {
        "audio_data": make_audio(),
    }

    values.update(overrides)

    return STTRequest(**values)


def make_segment(**overrides):

    values = {
        "start_seconds": 0.0,
        "end_seconds": 0.5,
        "text": "Hello MADHU",
    }

    values.update(overrides)

    return STTSegment(**values)


def make_stt_response(**overrides):

    values = {
        "text": "Hello MADHU",
        "language": "en",
        "language_probability": 0.98,
        "provider": "mock",
        "model": "test-stt-model",
        "audio_metadata": make_metadata(),
        "processing_seconds": 0.5,
        "segments": [make_segment()],
    }

    values.update(overrides)

    return STTResponse(**values)


def make_tts_request(**overrides):

    values = {
        "text": "Welcome to MADHU",
    }

    values.update(overrides)

    return TTSRequest(**values)


def make_tts_response(**overrides):

    values = {
        "audio_data": make_audio(),
        "audio_metadata": make_metadata(),
        "language": "en",
        "voice": "test-voice",
        "provider": "mock",
        "model": "test-tts-model",
        "processing_seconds": 0.4,
    }

    values.update(overrides)

    return TTSResponse(**values)


# --------------------------------------------------
# AUDIO METADATA TESTS
# --------------------------------------------------


def test_audio_metadata_defaults():

    metadata = make_metadata()

    assert metadata.audio_format == "wav"
    assert metadata.content_type == "audio/wav"
    assert metadata.size_bytes == 32044
    assert metadata.duration_seconds == 1.0
    assert metadata.sample_rate == 16000
    assert metadata.channels == 1
    assert metadata.sample_width_bytes == 2
    assert metadata.frame_count == 16000


@pytest.mark.parametrize(
    "sample_rate",
    [8000, 16000, 24000, 44100, 48000],
)
def test_supported_audio_sample_rates(sample_rate):

    metadata = make_metadata(
        sample_rate=sample_rate,
        frame_count=sample_rate,
        size_bytes=(sample_rate * 2) + 44,
    )

    assert metadata.sample_rate == sample_rate
    assert metadata.duration_seconds == 1.0


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("sample_width", [1, 2, 3, 4])
def test_supported_pcm_properties(
    channels,
    sample_width,
):

    audio_data = make_audio(
        channels=channels,
        sample_width=sample_width,
    )

    metadata = make_metadata(
        channels=channels,
        sample_width_bytes=sample_width,
        size_bytes=len(audio_data),
    )

    assert metadata.channels == channels
    assert metadata.sample_width_bytes == sample_width


@pytest.mark.parametrize(
    "field, value",
    [
        ("audio_format", "mp3"),
        ("content_type", "audio/mpeg"),
        ("size_bytes", 0),
        ("size_bytes", MAX_AUDIO_BYTES + 1),
        ("size_bytes", "32044"),
        ("duration_seconds", 0.0),
        ("duration_seconds", -1.0),
        ("duration_seconds", 301.0),
        ("duration_seconds", float("inf")),
        ("duration_seconds", float("nan")),
        ("sample_rate", 12345),
        ("sample_rate", "16000"),
        ("channels", 0),
        ("channels", 3),
        ("sample_width_bytes", 0),
        ("sample_width_bytes", 5),
        ("frame_count", 0),
        ("frame_count", -1),
        ("frame_count", "16000"),
    ],
)
def test_invalid_audio_metadata(field, value):

    with pytest.raises(ValidationError):
        make_metadata(**{field: value})


def test_audio_metadata_rejects_inconsistent_duration():

    with pytest.raises(
        ValidationError,
        match="Audio duration does not match frame count",
    ):
        make_metadata(duration_seconds=2.0)


def test_audio_metadata_rejects_insufficient_pcm_size():

    with pytest.raises(
        ValidationError,
        match="Audio size is inconsistent with PCM data",
    ):
        make_metadata(size_bytes=32043)


def test_audio_metadata_allows_additional_header_bytes():

    metadata = make_metadata(
        size_bytes=32100,
    )

    assert metadata.size_bytes == 32100


def test_audio_metadata_minimum_frame_count():

    metadata = make_metadata(
        frame_count=1,
        duration_seconds=1 / 16000,
        size_bytes=46,
    )

    assert metadata.frame_count == 1


def test_audio_metadata_maximum_duration():

    metadata = make_metadata(
        sample_rate=8000,
        frame_count=2400000,
        duration_seconds=300.0,
        size_bytes=4800044,
    )

    assert metadata.duration_seconds == 300.0


def test_audio_metadata_rejects_extra_fields():

    with pytest.raises(ValidationError):
        make_metadata(unknown_field=True)


# --------------------------------------------------
# STT REQUEST TESTS
# --------------------------------------------------


def test_stt_request_defaults():

    request = make_stt_request()

    assert request.audio_format == "wav"
    assert request.language is None
    assert request.include_timestamps is False
    assert request.audio_data == make_audio()


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi", None],
)
def test_stt_request_supported_languages(language):

    request = make_stt_request(
        language=language,
    )

    assert request.language == language


@pytest.mark.parametrize(
    "include_timestamps",
    [True, False],
)
def test_stt_request_timestamp_flag(
    include_timestamps,
):

    request = make_stt_request(
        include_timestamps=include_timestamps,
    )

    assert (
        request.include_timestamps
        is include_timestamps
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("audio_data", b""),
        ("audio_data", "not-bytes"),
        ("audio_data", bytearray(b"audio")),
        ("audio_data", None),
        ("audio_format", "mp3"),
        ("audio_format", "ogg"),
        ("language", "fr"),
        ("language", "EN"),
        ("language", ""),
        ("include_timestamps", "true"),
        ("include_timestamps", 1),
        ("include_timestamps", None),
    ],
)
def test_invalid_stt_request(field, value):

    with pytest.raises(ValidationError):
        make_stt_request(**{field: value})


def test_stt_request_maximum_audio_size():

    audio_data = b"\x00" * MAX_AUDIO_BYTES

    request = make_stt_request(
        audio_data=audio_data,
    )

    assert len(request.audio_data) == MAX_AUDIO_BYTES


def test_stt_request_rejects_oversized_audio():

    with pytest.raises(ValidationError):
        make_stt_request(
            audio_data=b"\x00" * (MAX_AUDIO_BYTES + 1),
        )


def test_stt_request_rejects_extra_fields():

    with pytest.raises(ValidationError):
        make_stt_request(
            unexpected_field=True,
        )


def test_stt_request_audio_hidden_from_repr():

    request = make_stt_request(
        audio_data=b"private-audio-content",
    )

    assert "private-audio-content" not in repr(request)
    assert "audio_data=" not in repr(request)


def test_stt_request_audio_excluded_from_serialization():

    request = make_stt_request()

    assert "audio_data" not in request.model_dump()

    assert "audio_data" not in request.model_dump_json()

    assert "audio_data" not in request.model_dump(
        include={"audio_data"},
    )


def test_stt_request_is_frozen():

    request = make_stt_request()

    with pytest.raises(ValidationError):
        request.language = "te"


# --------------------------------------------------
# STT SEGMENT TESTS
# --------------------------------------------------


def test_stt_segment_valid_values():

    segment = make_segment()

    assert segment.start_seconds == 0.0
    assert segment.end_seconds == 0.5
    assert segment.text == "Hello MADHU"


def test_stt_segment_normalizes_text():

    segment = make_segment(
        text="  Hello MADHU  ",
    )

    assert segment.text == "Hello MADHU"


@pytest.mark.parametrize(
    "field, value",
    [
        ("start_seconds", -0.1),
        ("start_seconds", 301.0),
        ("start_seconds", "0.0"),
        ("start_seconds", float("nan")),
        ("end_seconds", 0.0),
        ("end_seconds", -1.0),
        ("end_seconds", 301.0),
        ("end_seconds", float("inf")),
        ("end_seconds", float("nan")),
        ("text", ""),
        ("text", "   "),
        ("text", 123),
        ("text", "x" * (MAX_SEGMENT_TEXT_LENGTH + 1)),
    ],
)
def test_invalid_stt_segment(field, value):

    with pytest.raises(ValidationError):
        make_segment(**{field: value})


@pytest.mark.parametrize(
    "start, end",
    [
        (0.5, 0.5),
        (0.8, 0.2),
        (1.0, 0.5),
    ],
)
def test_stt_segment_rejects_invalid_timestamp_order(
    start,
    end,
):

    with pytest.raises(
        ValidationError,
        match="Segment end must be after segment start",
    ):
        make_segment(
            start_seconds=start,
            end_seconds=end,
        )


def test_stt_segment_maximum_text_length():

    segment = make_segment(
        text="x" * MAX_SEGMENT_TEXT_LENGTH,
    )

    assert len(segment.text) == MAX_SEGMENT_TEXT_LENGTH


def test_stt_segment_maximum_timestamp():

    segment = make_segment(
        start_seconds=299.0,
        end_seconds=300.0,
    )

    assert segment.end_seconds == 300.0


def test_stt_segment_text_hidden_from_repr():

    segment = make_segment(
        text="private-transcript",
    )

    assert "private-transcript" not in repr(segment)


def test_stt_segment_rejects_extra_fields():

    with pytest.raises(ValidationError):
        make_segment(
            unexpected_field=True,
        )


def test_stt_segment_is_frozen():

    segment = make_segment()

    with pytest.raises(ValidationError):
        segment.text = "Modified"


# --------------------------------------------------
# STT RESPONSE TESTS
# --------------------------------------------------


def test_stt_response_valid_values():

    response = make_stt_response()

    assert response.text == "Hello MADHU"
    assert response.language == "en"
    assert response.language_probability == 0.98
    assert response.provider == "mock"
    assert response.model == "test-stt-model"
    assert response.processing_seconds == 0.5
    assert len(response.segments) == 1


@pytest.mark.parametrize(
    "language, text",
    [
        ("en", "Hello MADHU"),
        ("te", "నమస్కారం"),
        ("hi", "नमस्ते"),
    ],
)
def test_stt_response_multilingual_text(
    language,
    text,
):

    response = make_stt_response(
        language=language,
        text=text,
        segments=[],
    )

    assert response.language == language
    assert response.text == text


@pytest.mark.parametrize(
    "probability",
    [None, 0.0, 0.5, 1.0],
)
def test_stt_response_probability_boundaries(
    probability,
):

    response = make_stt_response(
        language_probability=probability,
    )

    assert (
        response.language_probability
        == probability
    )


@pytest.mark.parametrize(
    "field, value",
    [
        ("text", ""),
        ("text", "   "),
        ("text", 123),
        ("text", "x" * (MAX_TRANSCRIPTION_LENGTH + 1)),
        ("language", "fr"),
        ("language", None),
        ("language_probability", -0.1),
        ("language_probability", 1.1),
        ("language_probability", float("nan")),
        ("language_probability", "0.9"),
        ("provider", ""),
        ("provider", "   "),
        ("provider", "x" * (MAX_PROVIDER_LENGTH + 1)),
        ("model", ""),
        ("model", "   "),
        ("model", "x" * (MAX_MODEL_LENGTH + 1)),
        ("processing_seconds", -1.0),
        ("processing_seconds", float("inf")),
        ("processing_seconds", float("nan")),
        ("processing_seconds", "0.5"),
        ("audio_metadata", None),
        ("segments", None),
        ("segments", "invalid"),
    ],
)
def test_invalid_stt_response(field, value):

    with pytest.raises(ValidationError):
        make_stt_response(**{field: value})


def test_stt_response_normalizes_text_fields():

    response = make_stt_response(
        text="  Hello MADHU  ",
        provider="  mock  ",
        model="  test-model  ",
    )

    assert response.text == "Hello MADHU"
    assert response.provider == "mock"
    assert response.model == "test-model"


def test_stt_response_allows_empty_segments():

    response = make_stt_response(
        segments=[],
    )

    assert response.segments == []


def test_stt_response_allows_adjacent_segments():

    response = make_stt_response(
        segments=[
            make_segment(
                start_seconds=0.0,
                end_seconds=0.5,
            ),
            make_segment(
                start_seconds=0.5,
                end_seconds=1.0,
            ),
        ],
    )

    assert len(response.segments) == 2


def test_stt_response_allows_timestamp_gaps():

    response = make_stt_response(
        segments=[
            make_segment(
                start_seconds=0.0,
                end_seconds=0.2,
            ),
            make_segment(
                start_seconds=0.6,
                end_seconds=0.9,
            ),
        ],
    )

    assert len(response.segments) == 2


def test_stt_response_rejects_overlapping_segments():

    with pytest.raises(
        ValidationError,
        match="Transcription segments must not overlap",
    ):
        make_stt_response(
            segments=[
                make_segment(
                    start_seconds=0.0,
                    end_seconds=0.6,
                ),
                make_segment(
                    start_seconds=0.5,
                    end_seconds=0.9,
                ),
            ],
        )


def test_stt_response_rejects_unordered_segments():

    with pytest.raises(ValidationError):
        make_stt_response(
            segments=[
                make_segment(
                    start_seconds=0.5,
                    end_seconds=0.8,
                ),
                make_segment(
                    start_seconds=0.0,
                    end_seconds=0.2,
                ),
            ],
        )


def test_stt_response_rejects_segments_outside_audio():

    with pytest.raises(
        ValidationError,
        match="Segment exceeds audio duration",
    ):
        make_stt_response(
            segments=[
                make_segment(
                    start_seconds=0.0,
                    end_seconds=1.1,
                ),
            ],
        )


def test_stt_response_maximum_segments():

    segments = [
        make_segment(
            start_seconds=index / MAX_SEGMENTS,
            end_seconds=(index + 1) / MAX_SEGMENTS,
            text="a",
        )
        for index in range(MAX_SEGMENTS)
    ]

    response = make_stt_response(
        segments=segments,
    )

    assert len(response.segments) == MAX_SEGMENTS


def test_stt_response_rejects_excessive_segments():

    segments = [
        make_segment()
    ] * (MAX_SEGMENTS + 1)

    with pytest.raises(ValidationError):
        make_stt_response(
            segments=segments,
        )


def test_stt_response_maximum_text_length():

    response = make_stt_response(
        text="x" * MAX_TRANSCRIPTION_LENGTH,
    )

    assert len(response.text) == MAX_TRANSCRIPTION_LENGTH


def test_stt_response_allows_zero_processing_time():

    response = make_stt_response(
        processing_seconds=0.0,
    )

    assert response.processing_seconds == 0.0


def test_stt_response_transcript_hidden_from_repr():

    response = make_stt_response(
        text="private-transcript",
        segments=[
            make_segment(
                text="private-segment",
            ),
        ],
    )

    assert "private-transcript" not in repr(response)
    assert "private-segment" not in repr(response)


def test_stt_response_serialization():

    response = make_stt_response()

    payload = response.model_dump()

    assert payload["text"] == "Hello MADHU"
    assert payload["language"] == "en"
    assert payload["audio_metadata"]["sample_rate"] == 16000
    assert len(payload["segments"]) == 1


def test_stt_response_json_round_trip():

    response = make_stt_response()

    restored = STTResponse.model_validate_json(
        response.model_dump_json(),
    )

    assert restored == response


def test_stt_response_rejects_extra_fields():

    with pytest.raises(ValidationError):
        make_stt_response(
            unexpected_field=True,
        )


def test_stt_response_is_frozen():

    response = make_stt_response()

    with pytest.raises(ValidationError):
        response.text = "Modified"


# --------------------------------------------------
# TTS REQUEST TESTS
# --------------------------------------------------


def test_tts_request_defaults():

    request = make_tts_request()

    assert request.text == "Welcome to MADHU"
    assert request.language == "en"
    assert request.voice is None
    assert request.speaking_rate == 1.0
    assert request.audio_format == "wav"
    assert request.sample_rate == 16000


@pytest.mark.parametrize(
    "language, text",
    [
        ("en", "Welcome"),
        ("te", "స్వాగతం"),
        ("hi", "स्वागत है"),
    ],
)
def test_tts_request_multilingual_text(
    language,
    text,
):

    request = make_tts_request(
        language=language,
        text=text,
    )

    assert request.language == language
    assert request.text == text


@pytest.mark.parametrize(
    "speaking_rate",
    [0.5, 0.75, 1.0, 1.5, 2.0],
)
def test_tts_request_speaking_rate_boundaries(
    speaking_rate,
):

    request = make_tts_request(
        speaking_rate=speaking_rate,
    )

    assert request.speaking_rate == speaking_rate


@pytest.mark.parametrize(
    "sample_rate",
    [8000, 16000, 24000, 44100, 48000],
)
def test_tts_request_supported_sample_rates(
    sample_rate,
):

    request = make_tts_request(
        sample_rate=sample_rate,
    )

    assert request.sample_rate == sample_rate


@pytest.mark.parametrize(
    "field, value",
    [
        ("text", ""),
        ("text", "   "),
        ("text", None),
        ("text", 123),
        ("text", "x" * (MAX_TTS_TEXT_LENGTH + 1)),
        ("language", "fr"),
        ("language", None),
        ("voice", ""),
        ("voice", "   "),
        ("voice", 123),
        ("voice", "x" * (MAX_VOICE_NAME_LENGTH + 1)),
        ("speaking_rate", 0.49),
        ("speaking_rate", 2.01),
        ("speaking_rate", float("inf")),
        ("speaking_rate", float("nan")),
        ("speaking_rate", "1.0"),
        ("audio_format", "mp3"),
        ("sample_rate", 12345),
        ("sample_rate", "16000"),
    ],
)
def test_invalid_tts_request(field, value):

    with pytest.raises(ValidationError):
        make_tts_request(**{field: value})


def test_tts_request_normalizes_text_and_voice():

    request = make_tts_request(
        text="  Welcome to MADHU  ",
        voice="  test-voice  ",
    )

    assert request.text == "Welcome to MADHU"
    assert request.voice == "test-voice"


def test_tts_request_maximum_text_length():

    request = make_tts_request(
        text="x" * MAX_TTS_TEXT_LENGTH,
    )

    assert len(request.text) == MAX_TTS_TEXT_LENGTH


def test_tts_request_maximum_voice_length():

    request = make_tts_request(
        voice="x" * MAX_VOICE_NAME_LENGTH,
    )

    assert len(request.voice) == MAX_VOICE_NAME_LENGTH


def test_tts_request_text_hidden_from_repr():

    request = make_tts_request(
        text="private-synthesis-text",
    )

    assert "private-synthesis-text" not in repr(request)


def test_tts_request_json_round_trip():

    request = make_tts_request(
        language="te",
        voice="test-voice",
    )

    restored = TTSRequest.model_validate_json(
        request.model_dump_json(),
    )

    assert restored == request


def test_tts_request_rejects_extra_fields():

    with pytest.raises(ValidationError):
        make_tts_request(
            unexpected_field=True,
        )


def test_tts_request_is_frozen():

    request = make_tts_request()

    with pytest.raises(ValidationError):
        request.text = "Modified"


# --------------------------------------------------
# TTS RESPONSE TESTS
# --------------------------------------------------


def test_tts_response_valid_values():

    response = make_tts_response()

    assert response.audio_data == make_audio()
    assert response.audio_metadata.size_bytes == 32044
    assert response.language == "en"
    assert response.voice == "test-voice"
    assert response.provider == "mock"
    assert response.model == "test-tts-model"
    assert response.processing_seconds == 0.4


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_tts_response_supported_languages(language):

    response = make_tts_response(
        language=language,
    )

    assert response.language == language


@pytest.mark.parametrize(
    "field, value",
    [
        ("audio_data", b""),
        ("audio_data", "invalid"),
        ("audio_data", None),
        ("audio_data", bytearray(b"audio")),
        ("audio_metadata", None),
        ("language", "fr"),
        ("language", None),
        ("voice", ""),
        ("voice", "   "),
        ("voice", "x" * (MAX_VOICE_NAME_LENGTH + 1)),
        ("provider", ""),
        ("provider", "   "),
        ("provider", "x" * (MAX_PROVIDER_LENGTH + 1)),
        ("model", ""),
        ("model", "   "),
        ("model", "x" * (MAX_MODEL_LENGTH + 1)),
        ("processing_seconds", -1.0),
        ("processing_seconds", float("inf")),
        ("processing_seconds", float("nan")),
        ("processing_seconds", "0.5"),
    ],
)
def test_invalid_tts_response(field, value):

    with pytest.raises(ValidationError):
        make_tts_response(**{field: value})


def test_tts_response_rejects_oversized_audio():

    with pytest.raises(ValidationError):
        make_tts_response(
            audio_data=b"\x00" * (MAX_AUDIO_BYTES + 1),
        )


@pytest.mark.parametrize(
    "size_difference",
    [-1, 1, 100],
)
def test_tts_response_rejects_audio_size_mismatch(
    size_difference,
):

    with pytest.raises(
        ValidationError,
        match="Generated audio size does not match metadata",
    ):
        make_tts_response(
            audio_data=b"\x00" * (32044 + size_difference),
        )


def test_tts_response_normalizes_metadata():

    response = make_tts_response(
        voice="  test-voice  ",
        provider="  mock  ",
        model="  test-model  ",
    )

    assert response.voice == "test-voice"
    assert response.provider == "mock"
    assert response.model == "test-model"


def test_tts_response_allows_zero_processing_time():

    response = make_tts_response(
        processing_seconds=0.0,
    )

    assert response.processing_seconds == 0.0


def test_tts_response_audio_hidden_from_repr():

    audio_data = b"private-audio-content".ljust(
        32044,
        b"\x00",
    )

    response = make_tts_response(
        audio_data=audio_data,
    )

    assert "private-audio-content" not in repr(response)
    assert "audio_data=" not in repr(response)


def test_tts_response_audio_excluded_from_serialization():

    response = make_tts_response()

    payload = response.model_dump()

    assert "audio_data" not in payload
    assert "audio_data" not in response.model_dump_json()

    assert "audio_data" not in response.model_dump(
        include={"audio_data"},
    )

    assert payload["audio_metadata"]["size_bytes"] == 32044


def test_tts_response_rejects_extra_fields():

    with pytest.raises(ValidationError):
        make_tts_response(
            unexpected_field=True,
        )


def test_tts_response_is_frozen():

    response = make_tts_response()

    with pytest.raises(ValidationError):
        response.voice = "modified"


# --------------------------------------------------
# SCHEMA REVALIDATION TESTS
# --------------------------------------------------


def test_stt_request_revalidates_modified_instance():

    request = make_stt_request()

    invalid_request = request.model_copy(
        update={"audio_data": b""},
    )

    with pytest.raises(ValidationError):
        STTRequest.model_validate(invalid_request)


def test_tts_request_revalidates_modified_instance():

    request = make_tts_request()

    invalid_request = request.model_copy(
        update={"speaking_rate": 3.0},
    )

    with pytest.raises(ValidationError):
        TTSRequest.model_validate(invalid_request)


def test_stt_response_revalidates_nested_metadata():

    metadata = make_metadata().model_copy(
        update={"duration_seconds": 2.0},
    )

    with pytest.raises(ValidationError):
        make_stt_response(
            audio_metadata=metadata,
        )


def test_tts_response_revalidates_nested_metadata():

    metadata = make_metadata().model_copy(
        update={"frame_count": 0},
    )

    with pytest.raises(ValidationError):
        make_tts_response(
            audio_metadata=metadata,
        )


def test_stt_response_revalidates_nested_segments():

    segment = make_segment().model_copy(
        update={"end_seconds": -1.0},
    )

    with pytest.raises(ValidationError):
        make_stt_response(
            segments=[segment],
        )


def test_stt_response_revalidates_mutated_segment_list():

    response = make_stt_response()

    response.segments.append(
        make_segment(),
    )

    with pytest.raises(ValidationError):
        STTResponse.model_validate(response)


# --------------------------------------------------
# VALIDATION ERROR PRIVACY TESTS
# --------------------------------------------------


def test_stt_validation_error_hides_audio_input():

    sensitive_audio = "private-audio-content"

    with pytest.raises(ValidationError) as exc_info:
        make_stt_request(
            audio_data=sensitive_audio,
        )

    assert sensitive_audio not in str(exc_info.value)


def test_tts_validation_error_hides_text_input():

    sensitive_text = (
        "private-customer-text"
        * MAX_TTS_TEXT_LENGTH
    )

    with pytest.raises(ValidationError) as exc_info:
        make_tts_request(
            text=sensitive_text,
        )

    assert "private-customer-text" not in str(
        exc_info.value
    )


# --------------------------------------------------
# SCHEMA AND CONTENT VALIDATION BOUNDARY
# --------------------------------------------------


def test_stt_schema_does_not_parse_audio_content():

    request = make_stt_request(
        audio_data=b"not-a-real-wav-file",
    )

    assert request.audio_data == b"not-a-real-wav-file"


def test_tts_schema_does_not_parse_audio_content():

    audio_data = b"\x00" * 32044

    response = make_tts_response(
        audio_data=audio_data,
    )

    assert response.audio_data == audio_data

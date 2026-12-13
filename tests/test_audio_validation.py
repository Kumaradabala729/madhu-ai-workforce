
import io
import struct
import wave

from unittest.mock import patch

import pytest

from app.core.config import settings

from app.core.voice_exceptions import (
    VoiceAudioValidationError,
    VoiceUnsupportedFormatError,
    VoiceAudioTooLargeError,
    VoiceAudioDurationError,
    VoiceConfigurationError,
)

from app.schemas.voice import (
    AudioMetadata,
    MAX_AUDIO_BYTES,
    MAX_AUDIO_DURATION_SECONDS,
)

from app.services.audio_validation import (
    MAX_WAV_CHUNKS,
    validate_wav_audio,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_configuration(**overrides):

    values = {
        "voice_enabled": False,
        "voice_stt_enabled": False,
        "voice_tts_enabled": False,
        "voice_max_audio_bytes": 5 * 1024 * 1024,
        "voice_max_audio_duration_seconds": 60,
    }

    values.update(overrides)

    return settings.model_copy(update=values)


def make_chunk(chunk_id, payload):

    padding = b"\x00" if len(payload) % 2 else b""

    return (
        chunk_id
        + struct.pack("<I", len(payload))
        + payload
        + padding
    )


def make_riff(*chunks):

    body = b"WAVE" + b"".join(chunks)

    return (
        b"RIFF"
        + struct.pack("<I", len(body))
        + body
    )


def make_format_chunk(
    sample_rate=16000,
    channels=1,
    sample_width=2,
    format_code=1,
    extension=None,
):

    block_align = channels * sample_width

    payload = struct.pack(
        "<HHIIHH",
        format_code,
        channels,
        sample_rate,
        sample_rate * block_align,
        block_align,
        sample_width * 8,
    )

    if extension is not None:
        payload += extension

    return make_chunk(b"fmt ", payload)


def make_data_chunk(
    frame_count=16000,
    channels=1,
    sample_width=2,
):

    return make_chunk(
        b"data",
        b"\x00"
        * frame_count
        * channels
        * sample_width,
    )


def make_audio(
    sample_rate=16000,
    channels=1,
    sample_width=2,
    frame_count=16000,
):

    return make_riff(
        make_format_chunk(
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
        ),
        make_data_chunk(
            frame_count=frame_count,
            channels=channels,
            sample_width=sample_width,
        ),
    )


def replace_bytes(data, offset, replacement):

    return (
        data[:offset]
        + replacement
        + data[offset + len(replacement):]
    )


def validate(data, **overrides):

    return validate_wav_audio(
        data,
        configuration=make_configuration(
            **overrides,
        ),
    )


def assert_rejected(
    data,
    expected_error,
    **overrides,
):

    with pytest.raises(expected_error) as exc_info:

        validate(data, **overrides)

    assert type(exc_info.value) is expected_error

    assert exc_info.value.retryable is False

    assert str(exc_info.value) == (
        expected_error.default_message
    )


# --------------------------------------------------
# VALID PCM AUDIO TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "sample_rate",
    [8000, 16000, 24000, 44100, 48000],
)
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("sample_width", [1, 2, 3, 4])
def test_supported_pcm_combinations(
    sample_rate,
    channels,
    sample_width,
):

    data = make_audio(
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        frame_count=sample_rate,
    )

    metadata = validate(data)

    assert isinstance(metadata, AudioMetadata)

    assert metadata.audio_format == "wav"
    assert metadata.content_type == "audio/wav"
    assert metadata.size_bytes == len(data)
    assert metadata.duration_seconds == 1.0
    assert metadata.sample_rate == sample_rate
    assert metadata.channels == channels
    assert metadata.sample_width_bytes == sample_width
    assert metadata.frame_count == sample_rate


@pytest.mark.parametrize(
    "frame_count",
    [1, 2, 4095, 4096, 4097, 8192, 16000],
)
def test_pcm_frame_read_boundaries(frame_count):

    data = make_audio(
        frame_count=frame_count,
    )

    metadata = validate(data)

    assert metadata.frame_count == frame_count

    assert metadata.duration_seconds == (
        frame_count / 16000
    )


def test_valid_standard_library_wav():

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)

    metadata = validate(buffer.getvalue())

    assert metadata.frame_count == 16000
    assert metadata.duration_seconds == 1.0
    assert metadata.size_bytes == 32044


def test_valid_odd_sized_pcm_chunk():

    data = make_audio(
        sample_width=1,
        frame_count=3,
    )

    metadata = validate(data)

    assert metadata.frame_count == 3
    assert metadata.sample_width_bytes == 1
    assert metadata.size_bytes == 48


def test_valid_pcm_format_extension():

    data = make_riff(
        make_format_chunk(
            extension=b"\x00\x00",
        ),
        make_data_chunk(),
    )

    metadata = validate(data)

    assert metadata.duration_seconds == 1.0


# --------------------------------------------------
# OPTIONAL RIFF CHUNK TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [b"", b"a", b"ab", b"abc", b"metadata"],
)
@pytest.mark.parametrize(
    "position",
    ["before_format", "before_data", "after_data"],
)
def test_valid_optional_chunks(
    payload,
    position,
):

    optional_chunk = make_chunk(
        b"JUNK",
        payload,
    )

    format_chunk = make_format_chunk()
    data_chunk = make_data_chunk()

    if position == "before_format":

        chunks = [
            optional_chunk,
            format_chunk,
            data_chunk,
        ]

    elif position == "before_data":

        chunks = [
            format_chunk,
            optional_chunk,
            data_chunk,
        ]

    else:

        chunks = [
            format_chunk,
            data_chunk,
            optional_chunk,
        ]

    data = make_riff(*chunks)

    metadata = validate(data)

    assert metadata.frame_count == 16000
    assert metadata.size_bytes == len(data)


def test_valid_multiple_optional_chunks():

    data = make_riff(
        make_chunk(b"JUNK", b"metadata"),
        make_format_chunk(),
        make_chunk(b"LIST", b"INFO"),
        make_chunk(b"JUNK", b"abc"),
        make_data_chunk(),
        make_chunk(b"JUNK", b""),
    )

    metadata = validate(data)

    assert metadata.duration_seconds == 1.0


def test_exact_chunk_count_limit():

    optional_chunks = [
        make_chunk(b"JUNK", b"")
    ] * (MAX_WAV_CHUNKS - 2)

    data = make_riff(
        make_format_chunk(),
        *optional_chunks,
        make_data_chunk(),
    )

    metadata = validate(data)

    assert metadata.frame_count == 16000


def test_reject_excessive_chunk_count():

    optional_chunks = [
        make_chunk(b"JUNK", b"")
    ] * (MAX_WAV_CHUNKS - 1)

    data = make_riff(
        make_format_chunk(),
        *optional_chunks,
        make_data_chunk(),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


# --------------------------------------------------
# RAW INPUT VALIDATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        b"",
        None,
        "invalid-audio",
        123,
        True,
        bytearray(b"audio"),
        memoryview(b"audio"),
        [],
        {},
    ],
)
def test_invalid_raw_audio_types(data):

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "length",
    [1, 4, 8, 11, 12, 20, 43],
)
def test_incomplete_audio_headers(length):

    assert_rejected(
        b"\x00" * length,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "signature",
    [b"RIFX", b"RF64", b"OggS", b"fLaC", b"ID3x"],
)
def test_unsupported_audio_containers(signature):

    data = replace_bytes(
        make_audio(),
        0,
        signature,
    )

    assert_rejected(
        data,
        VoiceUnsupportedFormatError,
    )


@pytest.mark.parametrize(
    "signature",
    [b"AVI ", b"XXXX", b"wave", b"\x00" * 4],
)
def test_invalid_wave_signatures(signature):

    data = replace_bytes(
        make_audio(),
        8,
        signature,
    )

    assert_rejected(
        data,
        VoiceUnsupportedFormatError,
    )


# --------------------------------------------------
# RIFF SIZE VALIDATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "declared_size",
    [0, 1, 100, 32035, 32037, 0xFFFFFFFF],
)
def test_invalid_riff_declared_sizes(declared_size):

    data = replace_bytes(
        make_audio(),
        4,
        struct.pack("<I", declared_size),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "removed_bytes",
    [1, 2, 10, 100, 1000],
)
def test_truncated_audio_payload(removed_bytes):

    data = make_audio()[:-removed_bytes]

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "extra",
    [b"x", b"xx", b"unexpected-trailing-data"],
)
def test_unexpected_trailing_bytes(extra):

    assert_rejected(
        make_audio() + extra,
        VoiceAudioValidationError,
    )


# --------------------------------------------------
# FORMAT CHUNK VALIDATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "format_code",
    [0, 2, 3, 6, 7, 17, 65534, 65535],
)
def test_unsupported_pcm_format_codes(format_code):

    data = make_riff(
        make_format_chunk(
            format_code=format_code,
        ),
        make_data_chunk(),
    )

    assert_rejected(
        data,
        VoiceUnsupportedFormatError,
    )


@pytest.mark.parametrize(
    "channels",
    [0, 3, 4, 8, 65535],
)
def test_unsupported_channel_counts(channels):

    data = replace_bytes(
        make_audio(),
        22,
        struct.pack("<H", channels),
    )

    assert_rejected(
        data,
        VoiceUnsupportedFormatError,
    )


@pytest.mark.parametrize(
    "sample_rate",
    [0, 4000, 11025, 22050, 32000, 96000],
)
def test_unsupported_sample_rates(sample_rate):

    data = replace_bytes(
        make_audio(),
        24,
        struct.pack("<I", sample_rate),
    )

    assert_rejected(
        data,
        VoiceUnsupportedFormatError,
    )


@pytest.mark.parametrize(
    "bits_per_sample",
    [0, 1, 4, 12, 20, 40, 64],
)
def test_unsupported_pcm_bit_depths(bits_per_sample):

    data = replace_bytes(
        make_audio(),
        34,
        struct.pack("<H", bits_per_sample),
    )

    assert_rejected(
        data,
        VoiceUnsupportedFormatError,
    )


@pytest.mark.parametrize(
    "block_align",
    [0, 1, 3, 4, 65535],
)
def test_invalid_pcm_block_alignment(block_align):

    data = replace_bytes(
        make_audio(),
        32,
        struct.pack("<H", block_align),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "byte_rate",
    [0, 1, 16000, 31999, 32001, 0xFFFFFFFF],
)
def test_invalid_pcm_byte_rate(byte_rate):

    data = replace_bytes(
        make_audio(),
        28,
        struct.pack("<I", byte_rate),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "format_size",
    [0, 1, 8, 15, 17, 19, 20, 40],
)
def test_unsupported_format_chunk_sizes(format_size):

    data = make_riff(
        make_chunk(
            b"fmt ",
            b"\x00" * format_size,
        ),
        make_data_chunk(),
    )

    assert_rejected(
        data,
        VoiceUnsupportedFormatError,
    )


@pytest.mark.parametrize(
    "extension_size",
    [1, 2, 10, 65535],
)
def test_invalid_pcm_extension_size(extension_size):

    data = make_riff(
        make_format_chunk(
            extension=struct.pack(
                "<H",
                extension_size,
            ),
        ),
        make_data_chunk(),
    )

    assert_rejected(
        data,
        VoiceUnsupportedFormatError,
    )


# --------------------------------------------------
# MALFORMED CHUNK STRUCTURE TESTS
# --------------------------------------------------


def test_missing_format_chunk():

    data = make_riff(
        make_chunk(b"JUNK", b"\x00" * 16),
        make_data_chunk(),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_missing_data_chunk():

    data = make_riff(
        make_format_chunk(),
        make_chunk(b"JUNK", b"metadata"),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_duplicate_format_chunks():

    data = make_riff(
        make_format_chunk(),
        make_format_chunk(),
        make_data_chunk(),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_duplicate_data_chunks():

    data = make_riff(
        make_format_chunk(),
        make_data_chunk(),
        make_data_chunk(),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_data_chunk_before_format():

    data = make_riff(
        make_data_chunk(),
        make_format_chunk(),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_format_chunk_after_data():

    data = make_riff(
        make_format_chunk(),
        make_data_chunk(),
        make_format_chunk(),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_zero_length_data_chunk():

    data = make_audio(frame_count=0)

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "payload_size",
    [1, 3, 5, 7],
)
def test_incomplete_pcm_frame(payload_size):

    data = make_riff(
        make_format_chunk(),
        make_chunk(
            b"data",
            b"\x00" * payload_size,
        ),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "chunk_size",
    [32001, 64000, 0xFFFFFFFF],
)
def test_data_chunk_exceeds_container(chunk_size):

    data = replace_bytes(
        make_audio(),
        40,
        struct.pack("<I", chunk_size),
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


@pytest.mark.parametrize(
    "remaining_bytes",
    [1, 2, 3, 4, 5, 6, 7],
)
def test_incomplete_trailing_chunk_header(
    remaining_bytes,
):

    data = make_riff(
        make_format_chunk(),
        make_data_chunk(),
        b"x" * remaining_bytes,
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_optional_chunk_exceeds_container():

    invalid_chunk = (
        b"JUNK"
        + struct.pack("<I", 100)
        + b"abc"
    )

    data = make_riff(
        make_format_chunk(),
        make_data_chunk(),
        invalid_chunk,
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_missing_odd_chunk_padding():

    invalid_chunk = (
        b"JUNK"
        + struct.pack("<I", 3)
        + b"abc"
    )

    data = make_riff(
        make_format_chunk(),
        make_data_chunk(),
        invalid_chunk,
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


def test_missing_odd_pcm_padding():

    invalid_data_chunk = (
        b"data"
        + struct.pack("<I", 3)
        + b"\x00" * 3
    )

    data = make_riff(
        make_format_chunk(sample_width=1),
        invalid_data_chunk,
    )

    assert_rejected(
        data,
        VoiceAudioValidationError,
    )


# --------------------------------------------------
# CONFIGURED SIZE LIMIT TESTS
# --------------------------------------------------


def test_audio_exact_size_limit():

    data = make_audio(
        frame_count=490,
    )

    assert len(data) == 1024

    metadata = validate(
        data,
        voice_max_audio_bytes=1024,
    )

    assert metadata.size_bytes == 1024


def test_audio_below_size_limit():

    data = make_audio(
        frame_count=489,
    )

    metadata = validate(
        data,
        voice_max_audio_bytes=1024,
    )

    assert metadata.size_bytes == 1022


def test_audio_above_size_limit():

    data = make_audio(
        frame_count=491,
    )

    assert_rejected(
        data,
        VoiceAudioTooLargeError,
        voice_max_audio_bytes=1024,
    )


def test_audio_size_limit_checked_before_parsing():

    assert_rejected(
        b"X" * 1025,
        VoiceAudioTooLargeError,
        voice_max_audio_bytes=1024,
    )


def test_absolute_audio_size_limit():

    data = b"\x00" * (MAX_AUDIO_BYTES + 1)

    assert_rejected(
        data,
        VoiceAudioTooLargeError,
        voice_max_audio_bytes=MAX_AUDIO_BYTES,
    )


# --------------------------------------------------
# CONFIGURED DURATION LIMIT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "sample_rate",
    [8000, 16000, 24000, 44100, 48000],
)
def test_exact_duration_boundary(sample_rate):

    data = make_audio(
        sample_rate=sample_rate,
        frame_count=sample_rate,
    )

    metadata = validate(
        data,
        voice_max_audio_duration_seconds=1,
    )

    assert metadata.duration_seconds == 1.0


@pytest.mark.parametrize(
    "sample_rate",
    [8000, 16000, 24000, 44100, 48000],
)
def test_duration_exceeds_limit_by_one_frame(
    sample_rate,
):

    data = make_audio(
        sample_rate=sample_rate,
        frame_count=sample_rate + 1,
    )

    assert_rejected(
        data,
        VoiceAudioDurationError,
        voice_max_audio_duration_seconds=1,
    )


def test_duration_below_configured_limit():

    data = make_audio(
        frame_count=15999,
    )

    metadata = validate(
        data,
        voice_max_audio_duration_seconds=1,
    )

    assert metadata.duration_seconds < 1.0


def test_maximum_supported_duration():

    data = make_audio(
        sample_rate=8000,
        frame_count=8000 * MAX_AUDIO_DURATION_SECONDS,
    )

    metadata = validate(
        data,
        voice_max_audio_duration_seconds=(
            MAX_AUDIO_DURATION_SECONDS
        ),
    )

    assert metadata.duration_seconds == 300.0


# --------------------------------------------------
# INVALID CONFIGURATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "configuration",
    ["invalid", {}, [], 123, True],
)
def test_invalid_configuration_objects(configuration):

    with pytest.raises(VoiceConfigurationError):

        validate_wav_audio(
            make_audio(),
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        1023,
        MAX_AUDIO_BYTES + 1,
        True,
        1024.0,
        "1024",
        None,
    ],
)
def test_invalid_configured_audio_size(value):

    assert_rejected(
        make_audio(),
        VoiceConfigurationError,
        voice_max_audio_bytes=value,
    )


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        MAX_AUDIO_DURATION_SECONDS + 1,
        True,
        1.0,
        "60",
        None,
    ],
)
def test_invalid_configured_audio_duration(value):

    assert_rejected(
        make_audio(),
        VoiceConfigurationError,
        voice_max_audio_duration_seconds=value,
    )


def test_validation_available_with_features_disabled():

    configuration = make_configuration()

    assert configuration.voice_enabled is False

    metadata = validate_wav_audio(
        make_audio(),
        configuration=configuration,
    )

    assert metadata.duration_seconds == 1.0


# --------------------------------------------------
# STANDARD LIBRARY PARSER FAILURE TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    [
        wave.Error,
        EOFError,
        OSError,
        ValueError,
        struct.error,
    ],
)
def test_parser_errors_are_sanitized(error_class):

    private_message = "private-audio-parser-details"

    with patch(
        "app.services.audio_validation.wave.open",
        side_effect=error_class(private_message),
    ):

        with pytest.raises(
            VoiceAudioValidationError,
        ) as exc_info:

            validate(make_audio())

    error = exc_info.value

    assert private_message not in str(error)

    assert error.__suppress_context__ is True

    assert error.retryable is False


@pytest.mark.parametrize(
    "method, invalid_value, expected_error",
    [
        (
            "getcomptype",
            "COMPRESSED",
            VoiceUnsupportedFormatError,
        ),
        (
            "getframerate",
            8000,
            VoiceAudioValidationError,
        ),
        (
            "getnchannels",
            2,
            VoiceAudioValidationError,
        ),
        (
            "getsampwidth",
            4,
            VoiceAudioValidationError,
        ),
        (
            "getnframes",
            1,
            VoiceAudioValidationError,
        ),
    ],
)
def test_parser_metadata_mismatch(
    method,
    invalid_value,
    expected_error,
):

    with patch.object(
        wave.Wave_read,
        method,
        return_value=invalid_value,
    ):

        assert_rejected(
            make_audio(),
            expected_error,
        )


def test_parser_rejects_short_pcm_reads():

    with patch.object(
        wave.Wave_read,
        "readframes",
        return_value=b"",
    ):

        assert_rejected(
            make_audio(),
            VoiceAudioValidationError,
        )


def test_parser_rejects_excessive_pcm_reads():

    with patch.object(
        wave.Wave_read,
        "readframes",
        return_value=b"\x00" * 100000,
    ):

        assert_rejected(
            make_audio(),
            VoiceAudioValidationError,
        )


def test_parser_rejects_extra_decoded_frames():

    original_readframes = wave.Wave_read.readframes

    def readframes_with_extra_data(audio, count):

        result = original_readframes(
            audio,
            count,
        )

        if not result:
            return b"\x00\x00"

        return result

    with patch.object(
        wave.Wave_read,
        "readframes",
        readframes_with_extra_data,
    ):

        assert_rejected(
            make_audio(),
            VoiceAudioValidationError,
        )


def test_invalid_structure_rejected_before_wave_parser():

    with patch(
        "app.services.audio_validation.wave.open",
    ) as parser:

        assert_rejected(
            b"X" * 100,
            VoiceUnsupportedFormatError,
        )

        parser.assert_not_called()


def test_excessive_duration_rejected_before_wave_parser():

    with patch(
        "app.services.audio_validation.wave.open",
    ) as parser:

        assert_rejected(
            make_audio(frame_count=16001),
            VoiceAudioDurationError,
            voice_max_audio_duration_seconds=1,
        )

        parser.assert_not_called()


# --------------------------------------------------
# PRIVACY AND DETERMINISM TESTS
# --------------------------------------------------


def test_raw_audio_not_exposed_in_error_message():

    private_audio = b"private-customer-audio" * 10

    with pytest.raises(
        VoiceUnsupportedFormatError,
    ) as exc_info:

        validate(private_audio)

    assert "private-customer-audio" not in str(
        exc_info.value,
    )


def test_metadata_does_not_contain_audio_payload():

    metadata = validate(make_audio())

    payload = metadata.model_dump()

    assert "audio_data" not in payload

    assert "audio_data" not in (
        metadata.model_dump_json()
    )


def test_audio_validation_is_deterministic():

    data = make_audio()

    first = validate(data)
    second = validate(data)

    assert first == second


def test_audio_validation_does_not_modify_input():

    data = make_audio()

    original = bytes(data)

    validate(data)

    assert data == original


def test_silent_pcm_audio_is_structurally_valid():

    data = make_audio()

    metadata = validate(data)

    assert metadata.frame_count == 16000

    assert metadata.duration_seconds == 1.0


def test_audio_validation_uses_in_memory_buffer():

    original_wave_open = wave.open

    with patch(
        "app.services.audio_validation.wave.open",
        wraps=original_wave_open,
    ) as parser:

        validate(make_audio())

    parser.assert_called_once()

    arguments = parser.call_args.args

    assert isinstance(arguments[0], io.BytesIO)

    assert arguments[1] == "rb"

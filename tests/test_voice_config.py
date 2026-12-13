
import pytest

from pydantic import ValidationError

from app.core.config import Settings


# --------------------------------------------------
# TEST CONFIGURATION HELPER
# --------------------------------------------------


@pytest.fixture(autouse=True)
def isolate_voice_environment(monkeypatch):
    """Prevent environment variables from affecting tests."""

    for field_name in Settings.model_fields:
        if field_name.startswith("voice_"):
            monkeypatch.delenv(
                field_name.upper(),
                raising=False,
            )
            monkeypatch.delenv(
                field_name.lower(),
                raising=False,
            )


def make_settings(**overrides):
    """Create an isolated test configuration."""

    values = {
        "database_url": (
            "postgresql://test:test@localhost/test"
        ),
        "jwt_secret_key": "test-only-secret",
        "llm_enabled": False,
    }

    values.update(overrides)

    return Settings(
        _env_file=None,
        **values,
    )


# --------------------------------------------------
# DEFAULT CONFIGURATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "field, expected",
    [
        ("voice_enabled", False),
        ("voice_stt_enabled", False),
        ("voice_tts_enabled", False),
        ("voice_stt_provider", "faster_whisper"),
        ("voice_stt_model", "base"),
        ("voice_stt_device", "cpu"),
        ("voice_stt_compute_type", "int8"),
        ("voice_default_language", "en"),
        ("voice_max_audio_bytes", 5242880),
        ("voice_max_audio_duration_seconds", 60),
        ("voice_sample_rate", 16000),
        ("voice_stt_timeout_seconds", 60.0),
        ("voice_tts_timeout_seconds", 30.0),
        ("voice_tts_max_text_length", 2000),
        ("voice_tts_speaking_rate", 1.0),
        ("voice_stt_cpu_threads", 2),
        ("voice_max_concurrent_requests", 1),
    ],
)
def test_voice_configuration_defaults(field, expected):
    configuration = make_settings()

    assert getattr(configuration, field) == expected


# --------------------------------------------------
# FEATURE DEPENDENCY TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "stt_enabled, tts_enabled",
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_voice_enabled_feature_combinations(
    stt_enabled,
    tts_enabled,
):
    configuration = make_settings(
        voice_enabled=True,
        voice_stt_enabled=stt_enabled,
        voice_tts_enabled=tts_enabled,
    )

    assert configuration.voice_enabled is True
    assert configuration.voice_stt_enabled is stt_enabled
    assert configuration.voice_tts_enabled is tts_enabled


@pytest.mark.parametrize(
    "stt_enabled, tts_enabled",
    [
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_voice_disabled_rejects_enabled_subfeatures(
    stt_enabled,
    tts_enabled,
):
    with pytest.raises(
        ValidationError,
        match="Voice AI must be enabled",
    ):
        make_settings(
            voice_enabled=False,
            voice_stt_enabled=stt_enabled,
            voice_tts_enabled=tts_enabled,
        )


# --------------------------------------------------
# DEVICE AND COMPUTE CONFIGURATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "device, compute_type",
    [
        ("cpu", "int8"),
        ("cpu", "float32"),
        ("cuda", "int8"),
        ("cuda", "float16"),
        ("cuda", "float32"),
    ],
)
def test_valid_voice_compute_configuration(
    device,
    compute_type,
):
    configuration = make_settings(
        voice_enabled=True,
        voice_stt_enabled=True,
        voice_stt_device=device,
        voice_stt_compute_type=compute_type,
    )

    assert configuration.voice_stt_device == device

    assert (
        configuration.voice_stt_compute_type
        == compute_type
    )


@pytest.mark.parametrize(
    "voice_enabled",
    [False, True],
)
def test_cpu_rejects_float16(voice_enabled):
    with pytest.raises(
        ValidationError,
        match="Float16 speech processing",
    ):
        make_settings(
            voice_enabled=voice_enabled,
            voice_stt_device="cpu",
            voice_stt_compute_type="float16",
        )


# --------------------------------------------------
# SUPPORTED MODEL TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        "tiny",
        "base",
        "small",
        "medium",
        "large-v3",
    ],
)
def test_supported_voice_models(model):
    configuration = make_settings(
        voice_stt_model=model,
    )

    assert configuration.voice_stt_model == model


# --------------------------------------------------
# SUPPORTED LANGUAGE TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_supported_voice_languages(language):
    configuration = make_settings(
        voice_default_language=language,
    )

    assert configuration.voice_default_language == language


# --------------------------------------------------
# SUPPORTED SAMPLE RATE TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "sample_rate",
    [
        8000,
        16000,
        24000,
        44100,
        48000,
    ],
)
def test_supported_voice_sample_rates(sample_rate):
    configuration = make_settings(
        voice_sample_rate=sample_rate,
    )

    assert configuration.voice_sample_rate == sample_rate


# --------------------------------------------------
# INVALID CONFIGURATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("voice_stt_provider", "unknown"),
        ("voice_stt_model", "unknown"),
        ("voice_stt_device", "unknown"),
        ("voice_stt_compute_type", "unknown"),
        ("voice_default_language", "unknown"),
        ("voice_sample_rate", 12345),
        ("voice_max_audio_bytes", 1023),
        ("voice_max_audio_bytes", 26214401),
        ("voice_max_audio_duration_seconds", 0),
        ("voice_max_audio_duration_seconds", 301),
        ("voice_stt_timeout_seconds", 0),
        ("voice_stt_timeout_seconds", 301),
        ("voice_tts_timeout_seconds", 0),
        ("voice_tts_timeout_seconds", 301),
        ("voice_tts_max_text_length", 0),
        ("voice_tts_max_text_length", 10001),
        ("voice_tts_speaking_rate", 0.49),
        ("voice_tts_speaking_rate", 2.01),
        ("voice_stt_cpu_threads", 0),
        ("voice_stt_cpu_threads", 33),
        ("voice_max_concurrent_requests", 0),
        ("voice_max_concurrent_requests", 17),
    ],
)
def test_invalid_voice_configuration(field, value):
    with pytest.raises(ValidationError) as exc_info:
        make_settings(
            **{field: value},
        )

    errors = exc_info.value.errors()

    assert any(
        error["loc"] == (field,)
        for error in errors
    )


# --------------------------------------------------
# CONFIGURATION BOUNDARY TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("voice_max_audio_bytes", 1024),
        ("voice_max_audio_bytes", 26214400),
        ("voice_max_audio_duration_seconds", 1),
        ("voice_max_audio_duration_seconds", 300),
        ("voice_stt_timeout_seconds", 0.1),
        ("voice_stt_timeout_seconds", 300),
        ("voice_tts_timeout_seconds", 0.1),
        ("voice_tts_timeout_seconds", 300),
        ("voice_tts_max_text_length", 1),
        ("voice_tts_max_text_length", 10000),
        ("voice_tts_speaking_rate", 0.5),
        ("voice_tts_speaking_rate", 2.0),
        ("voice_stt_cpu_threads", 1),
        ("voice_stt_cpu_threads", 32),
        ("voice_max_concurrent_requests", 1),
        ("voice_max_concurrent_requests", 16),
    ],
)
def test_voice_configuration_boundaries(field, value):
    configuration = make_settings(
        **{field: value},
    )

    assert getattr(configuration, field) == value


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION TESTS
# --------------------------------------------------


def test_voice_configuration_environment_overrides(
    monkeypatch,
):
    monkeypatch.setenv("VOICE_ENABLED", "true")
    monkeypatch.setenv("VOICE_STT_ENABLED", "true")
    monkeypatch.setenv("VOICE_STT_MODEL", "small")
    monkeypatch.setenv("VOICE_DEFAULT_LANGUAGE", "te")
    monkeypatch.setenv("VOICE_STT_CPU_THREADS", "4")
    monkeypatch.setenv("VOICE_MAX_AUDIO_DURATION_SECONDS", "90")

    configuration = make_settings()

    assert configuration.voice_enabled is True
    assert configuration.voice_stt_enabled is True
    assert configuration.voice_tts_enabled is False
    assert configuration.voice_stt_model == "small"
    assert configuration.voice_default_language == "te"
    assert configuration.voice_stt_cpu_threads == 4
    assert configuration.voice_max_audio_duration_seconds == 90


def test_invalid_voice_environment_configuration(
    monkeypatch,
):
    monkeypatch.setenv("VOICE_ENABLED", "false")
    monkeypatch.setenv("VOICE_STT_ENABLED", "true")

    with pytest.raises(
        ValidationError,
        match="Voice AI must be enabled",
    ):
        make_settings()


def test_explicit_voice_configuration_overrides_environment(
    monkeypatch,
):
    monkeypatch.setenv("VOICE_ENABLED", "true")
    monkeypatch.setenv("VOICE_STT_ENABLED", "true")

    configuration = make_settings(
        voice_enabled=False,
        voice_stt_enabled=False,
    )

    assert configuration.voice_enabled is False
    assert configuration.voice_stt_enabled is False


# --------------------------------------------------
# EXISTING CONFIGURATION COMPATIBILITY
# --------------------------------------------------


def test_voice_configuration_preserves_llm_defaults():
    configuration = make_settings()

    assert configuration.llm_enabled is False
    assert configuration.llm_provider == "openai_compatible"
    assert configuration.voice_enabled is False


def test_voice_configuration_preserves_worker_defaults():
    configuration = make_settings(
        notification_worker_interval_seconds=300,
        notification_worker_retry_interval_seconds=60,
        notification_worker_stale_after_seconds=900,
    )

    assert (
        configuration.notification_worker_interval_seconds
        == 300
    )

    assert (
        configuration.notification_worker_retry_interval_seconds
        == 60
    )

    assert (
        configuration.notification_worker_stale_after_seconds
        == 900
    )


def test_voice_configuration_does_not_require_llm():
    configuration = make_settings(
        voice_enabled=True,
        voice_stt_enabled=True,
        llm_enabled=False,
    )

    assert configuration.voice_enabled is True
    assert configuration.voice_stt_enabled is True
    assert configuration.llm_enabled is False

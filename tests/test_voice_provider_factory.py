
import inspect
import traceback

from unittest.mock import Mock

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceError,
    VoiceDisabledError,
    VoiceConfigurationError,
    VoiceAuthenticationError,
    VoiceRequestError,
    VoiceAudioValidationError,
    VoiceUnsupportedFormatError,
    VoiceAudioTooLargeError,
    VoiceAudioDurationError,
    VoiceNoSpeechError,
    VoiceTimeoutError,
    VoiceConnectionError,
    VoiceRateLimitError,
    VoiceProviderError,
    VoiceResourceBusyError,
    VoiceResponseError,
)

from app.services import voice_providers

from app.services.voice_providers import (
    BaseSTTProvider,
    BaseTTSProvider,
    create_stt_provider,
    create_tts_provider,
)

from app.services.voice_providers import factory


# --------------------------------------------------
# TEST CONSTANTS
# --------------------------------------------------


FACTORIES = (
    create_stt_provider,
    create_tts_provider,
)

VOICE_ERROR_CLASSES = (
    VoiceError,
    VoiceDisabledError,
    VoiceConfigurationError,
    VoiceAuthenticationError,
    VoiceRequestError,
    VoiceAudioValidationError,
    VoiceUnsupportedFormatError,
    VoiceAudioTooLargeError,
    VoiceAudioDurationError,
    VoiceNoSpeechError,
    VoiceTimeoutError,
    VoiceConnectionError,
    VoiceRateLimitError,
    VoiceProviderError,
    VoiceResourceBusyError,
    VoiceResponseError,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_configuration(**overrides):

    values = {
        "voice_enabled": False,
        "voice_stt_enabled": False,
        "voice_tts_enabled": False,
        "voice_stt_provider": "faster_whisper",
        "voice_stt_model": "base",
        "voice_stt_device": "cpu",
        "voice_stt_compute_type": "int8",
        "voice_stt_cpu_threads": 2,
        "voice_max_audio_bytes": 5 * 1024 * 1024,
        "voice_max_audio_duration_seconds": 60,
        "voice_stt_timeout_seconds": 60.0,
        "voice_tts_timeout_seconds": 30.0,
        "voice_max_concurrent_requests": 1,
    }

    values.update(overrides)

    return settings.model_copy(
        update=values,
    )


def enabled_configuration():

    return make_configuration(
        voice_enabled=True,
        voice_stt_enabled=True,
        voice_tts_enabled=True,
    )


def assert_voice_error(
    error_class,
    operation,
):

    with pytest.raises(error_class) as exc_info:

        operation()

    error = exc_info.value

    assert type(error) is error_class

    assert str(error) == (
        error_class.default_message
    )

    assert isinstance(error, VoiceError)

    return error


# --------------------------------------------------
# MOCK PROVIDERS
# --------------------------------------------------


class MockSTTProvider(BaseSTTProvider):

    def __init__(
        self,
        name="faster_whisper",
    ):

        self.name = name

    @property
    def provider_name(self):

        return self.name

    def transcribe(
        self,
        request,
        *,
        audio_metadata,
    ):

        raise NotImplementedError


class MockTTSProvider(BaseTTSProvider):

    def __init__(
        self,
        name="mock_tts",
    ):

        self.name = name

    @property
    def provider_name(self):

        return self.name

    def synthesize(self, request):

        raise NotImplementedError


class BrokenSTTProvider(MockSTTProvider):

    @property
    def provider_name(self):

        raise RuntimeError(
            "Private STT provider information"
        )


class BrokenTTSProvider(MockTTSProvider):

    @property
    def provider_name(self):

        raise RuntimeError(
            "Private TTS provider information"
        )


def make_provider(factory_function):

    if factory_function is create_stt_provider:

        return MockSTTProvider()

    return MockTTSProvider()


def make_builder(factory_function):

    return Mock(
        side_effect=lambda configuration: (
            make_provider(factory_function)
        ),
    )


# --------------------------------------------------
# PACKAGE EXPORT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "BaseSTTProvider",
        "BaseTTSProvider",
        "create_stt_provider",
        "create_tts_provider",
    ],
)
def test_public_package_exports(name):

    assert name in voice_providers.__all__

    assert hasattr(voice_providers, name)


def test_stt_factory_export_identity():

    assert (
        voice_providers.create_stt_provider
        is factory.create_stt_provider
    )


def test_tts_factory_export_identity():

    assert (
        voice_providers.create_tts_provider
        is factory.create_tts_provider
    )


def test_supported_stt_providers():

    assert factory.SUPPORTED_STT_PROVIDERS == (
        frozenset({"faster_whisper", "indicconformer", "multilingual"})
    )


# --------------------------------------------------
# FACTORY SIGNATURE TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_parameter_names(
    factory_function,
):

    signature = inspect.signature(
        factory_function,
    )

    assert list(signature.parameters) == [
        "configuration",
        "builder",
    ]


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_configuration_is_optional(
    factory_function,
):

    signature = inspect.signature(
        factory_function,
    )

    assert (
        signature.parameters[
            "configuration"
        ].default is None
    )


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_builder_is_keyword_only(
    factory_function,
):

    signature = inspect.signature(
        factory_function,
    )

    parameter = signature.parameters[
        "builder"
    ]

    assert (
        parameter.kind
        is inspect.Parameter.KEYWORD_ONLY
    )

    assert parameter.default is None


@pytest.mark.parametrize(
    "factory_function, expected_type",
    [
        (
            create_stt_provider,
            BaseSTTProvider,
        ),
        (
            create_tts_provider,
            BaseTTSProvider,
        ),
    ],
)
def test_factory_return_annotation(
    factory_function,
    expected_type,
):

    signature = inspect.signature(
        factory_function,
    )

    assert (
        signature.return_annotation
        is expected_type
    )


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_is_synchronous(
    factory_function,
):

    assert not inspect.iscoroutinefunction(
        factory_function,
    )


# --------------------------------------------------
# FEATURE FLAG TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_default_disabled_configuration(
    monkeypatch,
    factory_function,
):

    monkeypatch.setattr(
        factory,
        "settings",
        make_configuration(),
    )

    assert_voice_error(
        VoiceDisabledError,
        factory_function,
    )


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_global_disabled_never_calls_builder(
    factory_function,
):

    builder = make_builder(
        factory_function,
    )

    assert_voice_error(
        VoiceDisabledError,
        lambda: factory_function(
            make_configuration(),
            builder=builder,
        ),
    )

    builder.assert_not_called()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_individual_feature_disabled(
    factory_function,
):

    configuration = make_configuration(
        voice_enabled=True,
    )

    builder = make_builder(
        factory_function,
    )

    assert_voice_error(
        VoiceDisabledError,
        lambda: factory_function(
            configuration,
            builder=builder,
        ),
    )

    builder.assert_not_called()


def test_stt_disabled_when_only_tts_enabled():

    configuration = make_configuration(
        voice_enabled=True,
        voice_tts_enabled=True,
    )

    builder = make_builder(
        create_stt_provider,
    )

    assert_voice_error(
        VoiceDisabledError,
        lambda: create_stt_provider(
            configuration,
            builder=builder,
        ),
    )

    builder.assert_not_called()


def test_tts_disabled_when_only_stt_enabled():

    configuration = make_configuration(
        voice_enabled=True,
        voice_stt_enabled=True,
    )

    builder = make_builder(
        create_tts_provider,
    )

    assert_voice_error(
        VoiceDisabledError,
        lambda: create_tts_provider(
            configuration,
            builder=builder,
        ),
    )

    builder.assert_not_called()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_disabled_error_precedes_missing_builder(
    factory_function,
):

    assert_voice_error(
        VoiceDisabledError,
        lambda: factory_function(
            make_configuration(),
        ),
    )


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_disabled_error_precedes_invalid_builder(
    factory_function,
):

    assert_voice_error(
        VoiceDisabledError,
        lambda: factory_function(
            make_configuration(),
            builder=123,
        ),
    )


# --------------------------------------------------
# SUCCESSFUL INITIALIZATION TESTS
# --------------------------------------------------


def test_create_stt_provider():

    builder = make_builder(
        create_stt_provider,
    )

    provider = create_stt_provider(
        make_configuration(
            voice_enabled=True,
            voice_stt_enabled=True,
        ),
        builder=builder,
    )

    assert isinstance(
        provider,
        BaseSTTProvider,
    )

    assert (
        provider.provider_name
        == "faster_whisper"
    )

    builder.assert_called_once()


def test_create_tts_provider():

    builder = make_builder(
        create_tts_provider,
    )

    provider = create_tts_provider(
        make_configuration(
            voice_enabled=True,
            voice_tts_enabled=True,
        ),
        builder=builder,
    )

    assert isinstance(
        provider,
        BaseTTSProvider,
    )

    assert provider.provider_name == "mock_tts"

    builder.assert_called_once()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_both_features_enabled(
    factory_function,
):

    builder = make_builder(
        factory_function,
    )

    provider = factory_function(
        enabled_configuration(),
        builder=builder,
    )

    assert provider is not None

    builder.assert_called_once()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_builder_receives_validated_settings(
    factory_function,
):

    configuration = enabled_configuration()

    builder = make_builder(
        factory_function,
    )

    factory_function(
        configuration,
        builder=builder,
    )

    builder.assert_called_once()

    args, kwargs = builder.call_args

    assert len(args) == 1

    assert kwargs == {}

    received = args[0]

    assert isinstance(received, Settings)

    assert received is not configuration

    assert (
        received.model_dump()
        == configuration.model_dump()
    )


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_returns_exact_builder_instance(
    factory_function,
):

    provider = make_provider(
        factory_function,
    )

    builder = Mock(
        return_value=provider,
    )

    result = factory_function(
        enabled_configuration(),
        builder=builder,
    )

    assert result is provider


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_global_configuration_resolution(
    monkeypatch,
    factory_function,
):

    configuration = enabled_configuration()

    monkeypatch.setattr(
        factory,
        "settings",
        configuration,
    )

    builder = make_builder(
        factory_function,
    )

    provider = factory_function(
        builder=builder,
    )

    assert provider is not None

    received = builder.call_args.args[0]

    assert received is not configuration

    assert received.voice_enabled is True


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_explicit_configuration_overrides_global(
    monkeypatch,
    factory_function,
):

    monkeypatch.setattr(
        factory,
        "settings",
        make_configuration(),
    )

    builder = make_builder(
        factory_function,
    )

    provider = factory_function(
        enabled_configuration(),
        builder=builder,
    )

    assert provider is not None

    builder.assert_called_once()


# --------------------------------------------------
# MISSING AND INVALID BUILDER TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)

def test_missing_builder_contract(
    factory_function,
):

    configuration = enabled_configuration()

    if factory_function is create_stt_provider:

        from app.services.voice_providers.faster_whisper_provider import (
            FasterWhisperSTTProvider,
        )

        provider = factory_function(
            configuration,
        )

        assert isinstance(
            provider,
            FasterWhisperSTTProvider,
        )

        assert provider.provider_name == "faster_whisper"

        assert provider._model is None

    else:

        error = assert_voice_error(
            VoiceConfigurationError,
            lambda: factory_function(
                configuration,
            ),
        )

        assert error.retryable is False

@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "invalid_builder",
    [
        123,
        True,
        "",
        "invalid-builder",
        {},
        [],
        object(),
    ],
)
def test_noncallable_builder_rejected(
    factory_function,
    invalid_builder,
):

    assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            enabled_configuration(),
            builder=invalid_builder,
        ),
    )


# --------------------------------------------------
# INVALID CONFIGURATION OBJECT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "invalid_configuration",
    [
        {},
        [],
        123,
        True,
        "",
        "invalid",
        object(),
    ],
)
def test_invalid_configuration_object_rejected(
    factory_function,
    invalid_configuration,
):

    builder = make_builder(
        factory_function,
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            invalid_configuration,
            builder=builder,
        ),
    )

    builder.assert_not_called()


# --------------------------------------------------
# STRICT FEATURE FLAG TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "flag_name",
    [
        "voice_enabled",
        "voice_stt_enabled",
        "voice_tts_enabled",
    ],
)
@pytest.mark.parametrize(
    "invalid_value",
    [
        0,
        1,
        "true",
        "false",
        None,
        [],
    ],
)
def test_invalid_feature_flag_types(
    factory_function,
    flag_name,
    invalid_value,
):

    configuration = (
        enabled_configuration().model_copy(
            update={
                flag_name: invalid_value,
            },
        )
    )

    builder = make_builder(
        factory_function,
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            configuration,
            builder=builder,
        ),
    )

    builder.assert_not_called()


# --------------------------------------------------
# CONFIGURATION REVALIDATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "invalid_update",
    [
        {
            "voice_enabled": False,
            "voice_stt_enabled": True,
        },
        {
            "voice_enabled": False,
            "voice_tts_enabled": True,
        },
        {
            "voice_stt_provider": "unsupported",
        },
        {
            "voice_stt_model": "invalid",
        },
        {
            "voice_stt_device": "invalid",
        },
        {
            "voice_stt_compute_type": "invalid",
        },
        {
            "voice_stt_device": "cpu",
            "voice_stt_compute_type": "float16",
        },
        {
            "voice_default_language": "fr",
        },
        {
            "voice_sample_rate": 12345,
        },
        {
            "voice_max_audio_bytes": 0,
        },
        {
            "voice_max_audio_bytes": (
                25 * 1024 * 1024 + 1
            ),
        },
        {
            "voice_max_audio_duration_seconds": 0,
        },
        {
            "voice_max_audio_duration_seconds": 301,
        },
        {
            "voice_stt_timeout_seconds": 0,
        },
        {
            "voice_stt_timeout_seconds": 301,
        },
        {
            "voice_tts_timeout_seconds": 0,
        },
        {
            "voice_tts_timeout_seconds": 301,
        },
        {
            "voice_tts_max_text_length": 0,
        },
        {
            "voice_tts_max_text_length": 10001,
        },
        {
            "voice_tts_speaking_rate": 0.49,
        },
        {
            "voice_tts_speaking_rate": 2.01,
        },
        {
            "voice_stt_cpu_threads": 0,
        },
        {
            "voice_stt_cpu_threads": 33,
        },
        {
            "voice_max_concurrent_requests": 0,
        },
        {
            "voice_max_concurrent_requests": 17,
        },
    ],
)
def test_invalid_model_copy_updates_rejected(
    factory_function,
    invalid_update,
):

    configuration = (
        enabled_configuration().model_copy(
            update=invalid_update,
        )
    )

    builder = make_builder(
        factory_function,
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            configuration,
            builder=builder,
        ),
    )

    builder.assert_not_called()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_direct_invalid_attribute_update_rejected(
    factory_function,
):

    configuration = enabled_configuration()

    configuration.voice_stt_cpu_threads = -1

    builder = make_builder(
        factory_function,
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            configuration,
            builder=builder,
        ),
    )

    builder.assert_not_called()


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
def test_supported_stt_models(model):

    configuration = make_configuration(
        voice_enabled=True,
        voice_stt_enabled=True,
        voice_stt_model=model,
    )

    builder = make_builder(
        create_stt_provider,
    )

    create_stt_provider(
        configuration,
        builder=builder,
    )

    received = builder.call_args.args[0]

    assert received.voice_stt_model == model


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
def test_supported_compute_configurations(
    device,
    compute_type,
):

    configuration = make_configuration(
        voice_enabled=True,
        voice_stt_enabled=True,
        voice_stt_device=device,
        voice_stt_compute_type=compute_type,
    )

    builder = make_builder(
        create_stt_provider,
    )

    create_stt_provider(
        configuration,
        builder=builder,
    )

    received = builder.call_args.args[0]

    assert received.voice_stt_device == device

    assert (
        received.voice_stt_compute_type
        == compute_type
    )


# --------------------------------------------------
# INVALID PROVIDER RESULT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "invalid_provider",
    [
        None,
        123,
        True,
        "",
        "invalid",
        {},
        [],
        object(),
    ],
)
def test_invalid_provider_result_rejected(
    factory_function,
    invalid_provider,
):

    builder = Mock(
        return_value=invalid_provider,
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            enabled_configuration(),
            builder=builder,
        ),
    )

    builder.assert_called_once()


def test_tts_provider_rejected_by_stt_factory():

    builder = Mock(
        return_value=MockTTSProvider(),
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: create_stt_provider(
            enabled_configuration(),
            builder=builder,
        ),
    )


def test_stt_provider_rejected_by_tts_factory():

    builder = Mock(
        return_value=MockSTTProvider(),
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: create_tts_provider(
            enabled_configuration(),
            builder=builder,
        ),
    )


# --------------------------------------------------
# PROVIDER IDENTIFIER TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_name",
    [
        "unsupported",
        "mock_stt",
        "FASTER_WHISPER",
        "faster_whisper ",
        " faster_whisper",
        "",
        " ",
        None,
        123,
        True,
        "x" * 101,
    ],
)
def test_invalid_stt_identifier_rejected(
    invalid_name,
):

    builder = Mock(
        return_value=MockSTTProvider(
            name=invalid_name,
        ),
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: create_stt_provider(
            enabled_configuration(),
            builder=builder,
        ),
    )


@pytest.mark.parametrize(
    "invalid_name",
    [
        "",
        " ",
        "\t",
        "\n",
        " mock_tts",
        "mock_tts ",
        None,
        123,
        True,
        [],
        {},
        "x" * 101,
    ],
)
def test_invalid_tts_identifier_rejected(
    invalid_name,
):

    builder = Mock(
        return_value=MockTTSProvider(
            name=invalid_name,
        ),
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: create_tts_provider(
            enabled_configuration(),
            builder=builder,
        ),
    )


@pytest.mark.parametrize(
    "name",
    [
        "a",
        "mock_tts",
        "local_tts",
        "x" * 100,
    ],
)
def test_valid_tts_identifier_accepted(name):

    provider = MockTTSProvider(
        name=name,
    )

    result = create_tts_provider(
        enabled_configuration(),
        builder=Mock(
            return_value=provider,
        ),
    )

    assert result is provider

    assert result.provider_name == name


@pytest.mark.parametrize(
    "factory_function, provider_class",
    [
        (
            create_stt_provider,
            BrokenSTTProvider,
        ),
        (
            create_tts_provider,
            BrokenTTSProvider,
        ),
    ],
)
def test_broken_provider_identifier_sanitized(
    factory_function,
    provider_class,
):

    error = assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            enabled_configuration(),
            builder=Mock(
                return_value=provider_class(),
            ),
        ),
    )

    assert error.__suppress_context__ is True

    assert "Private" not in str(error)


# --------------------------------------------------
# STANDARDIZED EXCEPTION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "error_class",
    VOICE_ERROR_CLASSES,
)
def test_standardized_voice_exception_preserved(
    factory_function,
    error_class,
):

    original_error = error_class()

    builder = Mock(
        side_effect=original_error,
    )

    error = assert_voice_error(
        error_class,
        lambda: factory_function(
            enabled_configuration(),
            builder=builder,
        ),
    )

    assert error is not original_error
    assert type(error) is error_class
    assert str(error) == str(original_error)
    assert error.args == original_error.args

    assert (
        error.retryable
        == error_class.retryable
    )

    assert (
        error.error_code
        == error_class.error_code
    )

    builder.assert_called_once()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "error_class",
    [
        ImportError,
        ModuleNotFoundError,
    ],
)
def test_missing_dependency_translation(
    factory_function,
    error_class,
):

    builder = Mock(
        side_effect=error_class(
            "Private dependency path"
        ),
    )

    error = assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            enabled_configuration(),
            builder=builder,
        ),
    )

    assert error.retryable is False

    assert error.__suppress_context__ is True

    builder.assert_called_once()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "error_class",
    [
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        TimeoutError,
        ConnectionError,
        AttributeError,
    ],
)
def test_unexpected_initialization_failure(
    factory_function,
    error_class,
):

    builder = Mock(
        side_effect=error_class(
            "Private provider credentials"
        ),
    )

    error = assert_voice_error(
        VoiceProviderError,
        lambda: factory_function(
            enabled_configuration(),
            builder=builder,
        ),
    )

    assert error.retryable is True

    assert error.__suppress_context__ is True

    builder.assert_called_once()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "error_class",
    [
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_process_control_exceptions_not_swallowed(
    factory_function,
    error_class,
):

    builder = Mock(
        side_effect=error_class(),
    )

    with pytest.raises(error_class):

        factory_function(
            enabled_configuration(),
            builder=builder,
        )

    builder.assert_called_once()


# --------------------------------------------------
# PRIVACY AND ERROR SANITIZATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_unexpected_error_message_is_sanitized(
    factory_function,
):

    private_value = "PRIVATE_TEST_SECRET_123"

    builder = Mock(
        side_effect=RuntimeError(
            private_value,
        ),
    )

    error = assert_voice_error(
        VoiceProviderError,
        lambda: factory_function(
            enabled_configuration(),
            builder=builder,
        ),
    )

    assert private_value not in str(error)

    assert private_value not in repr(error)


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_displayed_traceback_suppresses_raw_error(
    factory_function,
):

    private_value = "PRIVATE_TRACEBACK_SECRET_456"

    builder = Mock(
        side_effect=RuntimeError(
            private_value,
        ),
    )

    error = assert_voice_error(
        VoiceProviderError,
        lambda: factory_function(
            enabled_configuration(),
            builder=builder,
        ),
    )

    displayed_traceback = "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )

    assert private_value not in (
        displayed_traceback
    )


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_invalid_configuration_error_is_sanitized(
    factory_function,
):

    private_value = "PRIVATE_INVALID_MODEL_789"

    configuration = (
        enabled_configuration().model_copy(
            update={
                "voice_stt_model": private_value,
            },
        )
    )

    builder = make_builder(
        factory_function,
    )

    error = assert_voice_error(
        VoiceConfigurationError,
        lambda: factory_function(
            configuration,
            builder=builder,
        ),
    )

    assert private_value not in str(error)

    assert private_value not in repr(error)

    assert error.__suppress_context__ is True

    builder.assert_not_called()


# --------------------------------------------------
# CONFIGURATION ISOLATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_builder_cannot_modify_original_settings(
    factory_function,
):

    configuration = enabled_configuration()

    original = configuration.model_dump()

    def builder(received):

        received.voice_stt_cpu_threads = 4

        received.voice_enabled = False

        return make_provider(
            factory_function,
        )

    factory_function(
        configuration,
        builder=builder,
    )

    assert (
        configuration.model_dump()
        == original
    )


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_original_settings_preserved_after_failure(
    factory_function,
):

    configuration = enabled_configuration()

    original = configuration.model_dump()

    def builder(received):

        received.voice_stt_cpu_threads = 4

        raise RuntimeError(
            "Initialization failed"
        )

    assert_voice_error(
        VoiceProviderError,
        lambda: factory_function(
            configuration,
            builder=builder,
        ),
    )

    assert (
        configuration.model_dump()
        == original
    )


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_separate_calls_receive_separate_settings(
    factory_function,
):

    configuration = enabled_configuration()

    builder = make_builder(
        factory_function,
    )

    factory_function(
        configuration,
        builder=builder,
    )

    factory_function(
        configuration,
        builder=builder,
    )

    first = builder.call_args_list[0].args[0]

    second = builder.call_args_list[1].args[0]

    assert first is not second

    assert first is not configuration

    assert second is not configuration

    assert first.model_dump() == (
        second.model_dump()
    )


# --------------------------------------------------
# PROVIDER LIFECYCLE TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_does_not_cache_provider(
    factory_function,
):

    configuration = enabled_configuration()

    builder = make_builder(
        factory_function,
    )

    first = factory_function(
        configuration,
        builder=builder,
    )

    second = factory_function(
        configuration,
        builder=builder,
    )

    assert first is not second

    assert builder.call_count == 2


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_does_not_retry_automatically(
    factory_function,
):

    builder = Mock(
        side_effect=VoiceTimeoutError(),
    )

    assert_voice_error(
        VoiceTimeoutError,
        lambda: factory_function(
            enabled_configuration(),
            builder=builder,
        ),
    )

    builder.assert_called_once()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_recovers_on_later_call(
    factory_function,
):

    provider = make_provider(
        factory_function,
    )

    builder = Mock(
        side_effect=[
            VoiceProviderError(),
            provider,
        ],
    )

    configuration = enabled_configuration()

    assert_voice_error(
        VoiceProviderError,
        lambda: factory_function(
            configuration,
            builder=builder,
        ),
    )

    result = factory_function(
        configuration,
        builder=builder,
    )

    assert result is provider

    assert builder.call_count == 2


def test_stt_and_tts_builders_are_independent():

    configuration = enabled_configuration()

    stt_builder = make_builder(
        create_stt_provider,
    )

    tts_builder = make_builder(
        create_tts_provider,
    )

    stt = create_stt_provider(
        configuration,
        builder=stt_builder,
    )

    tts_builder.assert_not_called()

    tts = create_tts_provider(
        configuration,
        builder=tts_builder,
    )

    assert isinstance(stt, BaseSTTProvider)

    assert isinstance(tts, BaseTTSProvider)

    stt_builder.assert_called_once()

    tts_builder.assert_called_once()


# --------------------------------------------------
# INTERNAL DEFENSIVE BRANCH TESTS
# --------------------------------------------------


def test_unknown_feature_rejected():

    assert_voice_error(
        VoiceConfigurationError,
        lambda: factory._require_voice_feature(
            enabled_configuration(),
            feature="unknown",
        ),
    )


def test_stt_allowlist_is_enforced(monkeypatch):

    monkeypatch.setattr(
        factory,
        "SUPPORTED_STT_PROVIDERS",
        frozenset(),
    )

    builder = make_builder(
        create_stt_provider,
    )

    assert_voice_error(
        VoiceConfigurationError,
        lambda: create_stt_provider(
            enabled_configuration(),
            builder=builder,
        ),
    )

    builder.assert_not_called()


# --------------------------------------------------
# GLOBAL CONFIGURATION SAFETY
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_global_settings_remain_unchanged(
    factory_function,
):

    original = settings.model_dump()

    builder = make_builder(
        factory_function,
    )

    factory_function(
        enabled_configuration(),
        builder=builder,
    )

    assert settings.model_dump() == original

# --------------------------------------------------
# DEFAULT FASTER WHISPER FACTORY INTEGRATION
# --------------------------------------------------


def make_default_stt_configuration(**overrides):

    values = settings.model_dump()

    values.update({
        "voice_enabled": True,
        "voice_stt_enabled": True,
        "voice_tts_enabled": False,
        "voice_stt_provider": "faster_whisper",
        "voice_stt_model": "base",
        "voice_stt_device": "cpu",
        "voice_stt_compute_type": "int8",
        "voice_stt_cpu_threads": 2,
        "voice_max_concurrent_requests": 1,
    })

    values.update(overrides)

    return Settings.model_validate(values)


def test_default_stt_factory_returns_concrete_provider():

    from app.services.voice_providers.faster_whisper_provider import (
        FasterWhisperSTTProvider,
    )

    provider = create_stt_provider(
        make_default_stt_configuration(),
    )

    assert isinstance(
        provider,
        FasterWhisperSTTProvider,
    )

    assert isinstance(
        provider,
        BaseSTTProvider,
    )

    assert provider.provider_name == "faster_whisper"

    assert provider._model is None


def test_default_stt_factory_accepts_explicit_none():

    from app.services.voice_providers.faster_whisper_provider import (
        FasterWhisperSTTProvider,
    )

    provider = create_stt_provider(
        make_default_stt_configuration(),
        builder=None,
    )

    assert isinstance(
        provider,
        FasterWhisperSTTProvider,
    )

    assert provider._model is None


def test_default_stt_factory_uses_global_configuration(
    monkeypatch,
):

    from app.services.voice_providers.faster_whisper_provider import (
        FasterWhisperSTTProvider,
    )

    monkeypatch.setattr(
        factory,
        "settings",
        make_default_stt_configuration(),
    )

    provider = create_stt_provider()

    assert isinstance(
        provider,
        FasterWhisperSTTProvider,
    )

    assert provider._model is None


def test_default_stt_factory_calls_trusted_builder(
    monkeypatch,
):

    from app.services.voice_providers import (
        faster_whisper_provider,
    )

    expected = make_provider(
        create_stt_provider,
    )

    builder = Mock(
        return_value=expected,
    )

    monkeypatch.setattr(
        faster_whisper_provider,
        "build_faster_whisper_provider",
        builder,
    )

    configuration = make_default_stt_configuration()

    provider = create_stt_provider(
        configuration,
    )

    assert provider is expected

    builder.assert_called_once()

    received = builder.call_args.args[0]

    assert isinstance(received, Settings)

    assert received is not configuration

    assert received.model_dump() == configuration.model_dump()


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "voice_enabled": False,
            "voice_stt_enabled": False,
        },
        {
            "voice_enabled": True,
            "voice_stt_enabled": False,
        },
    ],
)
def test_disabled_stt_never_calls_default_builder(
    monkeypatch,
    overrides,
):

    from app.services.voice_providers import (
        faster_whisper_provider,
    )

    builder = Mock()

    monkeypatch.setattr(
        faster_whisper_provider,
        "build_faster_whisper_provider",
        builder,
    )

    configuration = make_default_stt_configuration(
        **overrides,
    )

    with pytest.raises(VoiceDisabledError):

        create_stt_provider(
            configuration,
        )

    builder.assert_not_called()


def test_custom_builder_takes_precedence(
    monkeypatch,
):

    from app.services.voice_providers import (
        faster_whisper_provider,
    )

    default_builder = Mock()

    monkeypatch.setattr(
        faster_whisper_provider,
        "build_faster_whisper_provider",
        default_builder,
    )

    expected = make_provider(
        create_stt_provider,
    )

    custom_builder = Mock(
        return_value=expected,
    )

    provider = create_stt_provider(
        make_default_stt_configuration(),
        builder=custom_builder,
    )

    assert provider is expected

    custom_builder.assert_called_once()

    default_builder.assert_not_called()


@pytest.mark.parametrize(
    "invalid_builder",
    [
        False,
        0,
        "",
        [],
        {},
        object(),
    ],
)
def test_invalid_builder_does_not_trigger_default(
    monkeypatch,
    invalid_builder,
):

    from app.services.voice_providers import (
        faster_whisper_provider,
    )

    default_builder = Mock()

    monkeypatch.setattr(
        faster_whisper_provider,
        "build_faster_whisper_provider",
        default_builder,
    )

    with pytest.raises(VoiceConfigurationError):

        create_stt_provider(
            make_default_stt_configuration(),
            builder=invalid_builder,
        )

    default_builder.assert_not_called()


@pytest.mark.parametrize(
    "model_name",
    [
        "tiny",
        "small",
        "medium",
        "large-v3",
    ],
)
def test_default_factory_rejects_unverified_models(
    model_name,
):

    configuration = make_default_stt_configuration(
        voice_stt_model=model_name,
    )

    with pytest.raises(VoiceConfigurationError):

        create_stt_provider(
            configuration,
        )


def test_default_factory_rejects_unverified_device():

    configuration = make_default_stt_configuration(
        voice_stt_device="cuda",
    )

    with pytest.raises(VoiceConfigurationError):

        create_stt_provider(
            configuration,
        )


def test_default_factory_rejects_unverified_compute_type():

    configuration = make_default_stt_configuration(
        voice_stt_compute_type="float32",
    )

    with pytest.raises(VoiceConfigurationError):

        create_stt_provider(
            configuration,
        )


@pytest.mark.parametrize(
    "exception_class,expected_error",
    [
        (ImportError, VoiceConfigurationError),
        (ModuleNotFoundError, VoiceConfigurationError),
        (RuntimeError, VoiceProviderError),
        (OSError, VoiceProviderError),
    ],
)
def test_default_builder_failure_is_sanitized(
    monkeypatch,
    exception_class,
    expected_error,
):

    from app.services.voice_providers import (
        faster_whisper_provider,
    )

    builder = Mock(
        side_effect=exception_class(
            "PRIVATE_MODEL_INITIALIZATION_DETAILS"
        ),
    )

    monkeypatch.setattr(
        faster_whisper_provider,
        "build_faster_whisper_provider",
        builder,
    )

    with pytest.raises(expected_error) as error:

        create_stt_provider(
            make_default_stt_configuration(),
        )

    assert (
        "PRIVATE_MODEL_INITIALIZATION_DETAILS"
        not in str(error.value)
    )

    assert error.value.__suppress_context__ is True

    builder.assert_called_once()


def test_default_builder_invalid_provider_rejected(
    monkeypatch,
):

    from app.services.voice_providers import (
        faster_whisper_provider,
    )

    builder = Mock(
        return_value=object(),
    )

    monkeypatch.setattr(
        faster_whisper_provider,
        "build_faster_whisper_provider",
        builder,
    )

    with pytest.raises(VoiceConfigurationError):

        create_stt_provider(
            make_default_stt_configuration(),
        )


def test_default_factory_does_not_modify_global_flags():

    original_flags = (
        settings.voice_enabled,
        settings.voice_stt_enabled,
        settings.voice_tts_enabled,
        settings.llm_enabled,
    )

    create_stt_provider(
        make_default_stt_configuration(),
    )

    final_flags = (
        settings.voice_enabled,
        settings.voice_stt_enabled,
        settings.voice_tts_enabled,
        settings.llm_enabled,
    )

    assert final_flags == original_flags


def test_default_factory_returns_independent_instances():

    configuration = make_default_stt_configuration()

    first = create_stt_provider(
        configuration,
    )

    second = create_stt_provider(
        configuration,
    )

    assert first is not second

    assert first._model is None

    assert second._model is None


def test_tts_still_requires_explicit_builder():

    configuration = make_default_stt_configuration(
        voice_tts_enabled=True,
    )

    with pytest.raises(VoiceConfigurationError):

        create_tts_provider(
            configuration,
        )


from typing import Callable, Optional, Type, TypeVar



from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    sanitize_voice_error,
    VoiceError,
    VoiceDisabledError,
    VoiceConfigurationError,
    VoiceProviderError,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)

from app.services.voice_providers.tts_base import (
    BaseTTSProvider,
)


# --------------------------------------------------
# PROVIDER BUILDER TYPES
# --------------------------------------------------


STTProviderBuilder = Callable[
    [Settings],
    BaseSTTProvider,
]

TTSProviderBuilder = Callable[
    [Settings],
    BaseTTSProvider,
]

ProviderType = TypeVar(
    "ProviderType",
    BaseSTTProvider,
    BaseTTSProvider,
)


# --------------------------------------------------
# SUPPORTED STT PROVIDERS
# --------------------------------------------------


SUPPORTED_STT_PROVIDERS = frozenset({
    "faster_whisper",
    "indicconformer",
    "multilingual",
})


# --------------------------------------------------
# CONFIGURATION RESOLUTION
# --------------------------------------------------



def _resolve_configuration(
    configuration: Optional[Settings],
) -> Settings:
    """
    Resolve and revalidate voice configuration.

    Strict runtime type checks prevent invalid values
    introduced through unchecked model_copy updates
    or direct attribute modifications from being
    silently coerced during configuration validation.

    A separate validated configuration is returned
    to prevent provider builders from modifying the
    original application settings.
    """

    resolved = (
        configuration
        if configuration is not None
        else settings
    )

    if not isinstance(resolved, Settings):

        raise VoiceConfigurationError()

    # --------------------------------------------------
    # STRICT BOOLEAN FIELDS
    # --------------------------------------------------

    boolean_fields = (
        "voice_enabled",
        "voice_stt_enabled",
        "voice_tts_enabled",
    )

    for field_name in boolean_fields:

        value = getattr(
            resolved,
            field_name,
            None,
        )

        if type(value) is not bool:

            raise VoiceConfigurationError()

    # --------------------------------------------------
    # STRICT INTEGER FIELDS
    # --------------------------------------------------

    integer_fields = (
        "voice_max_audio_bytes",
        "voice_max_audio_duration_seconds",
        "voice_sample_rate",
        "voice_tts_max_text_length",
        "voice_stt_cpu_threads",
        "voice_max_concurrent_requests",
    )

    for field_name in integer_fields:

        value = getattr(
            resolved,
            field_name,
            None,
        )

        if type(value) is not int:

            raise VoiceConfigurationError()

    # --------------------------------------------------
    # STRICT NUMERIC FIELDS
    # --------------------------------------------------

    numeric_fields = (
        "voice_stt_timeout_seconds",
        "voice_tts_timeout_seconds",
        "voice_tts_speaking_rate",
    )

    for field_name in numeric_fields:

        value = getattr(
            resolved,
            field_name,
            None,
        )

        if type(value) not in (int, float):

            raise VoiceConfigurationError()

    # --------------------------------------------------
    # STRICT STRING FIELDS
    # --------------------------------------------------

    string_fields = (
        "voice_stt_provider",
        "voice_stt_model",
        "voice_stt_device",
        "voice_stt_compute_type",
        "voice_default_language",
    )

    for field_name in string_fields:

        value = getattr(
            resolved,
            field_name,
            None,
        )

        if type(value) is not str:

            raise VoiceConfigurationError()

    # --------------------------------------------------
    # CONFIGURATION REVALIDATION
    # --------------------------------------------------

    try:

        validated = Settings.model_validate(
            resolved.model_dump(
                warnings="error",
            )
        )

    except Exception:

        raise VoiceConfigurationError() from None

    return validated

# --------------------------------------------------
# FEATURE FLAG VALIDATION
# --------------------------------------------------


def _require_voice_feature(
    configuration: Settings,
    *,
    feature: str,
) -> None:
    """Require global and feature-specific enablement."""

    if configuration.voice_enabled is not True:

        raise VoiceDisabledError()

    if feature == "stt":

        if configuration.voice_stt_enabled is not True:

            raise VoiceDisabledError()

    elif feature == "tts":

        if configuration.voice_tts_enabled is not True:

            raise VoiceDisabledError()

    else:

        raise VoiceConfigurationError()


# --------------------------------------------------
# PROVIDER INITIALIZATION
# --------------------------------------------------


def _initialize_provider(
    *,
    configuration: Settings,
    builder: Optional[
        Callable[[Settings], ProviderType]
    ],
    expected_type: Type[ProviderType],
    expected_name: Optional[str] = None,
) -> ProviderType:
    """
    Initialize a compatible provider using a trusted builder.

    Builders are supplied by application code and must
    not be resolved from untrusted request input.

    No external engine is imported automatically.
    """

    if builder is None or not callable(builder):

        raise VoiceConfigurationError()

    try:

        provider = builder(configuration)

    except VoiceError as error:

        raise sanitize_voice_error(error) from None

    except ImportError:

        raise VoiceConfigurationError() from None

    except Exception:

        raise VoiceProviderError() from None

    if not isinstance(provider, expected_type):

        raise VoiceConfigurationError()

    try:

        provider_name = provider.provider_name

    except Exception:

        raise VoiceConfigurationError() from None

    if type(provider_name) is not str:

        raise VoiceConfigurationError()

    if not provider_name:

        raise VoiceConfigurationError()

    if provider_name != provider_name.strip():

        raise VoiceConfigurationError()

    if len(provider_name) > 100:

        raise VoiceConfigurationError()

    if (
        expected_name is not None
        and provider_name != expected_name
    ):

        raise VoiceConfigurationError()

    return provider


# --------------------------------------------------
# SPEECH-TO-TEXT PROVIDER FACTORY
# --------------------------------------------------

def create_stt_provider(
    configuration: Optional[Settings] = None,
    *,
    builder: Optional[STTProviderBuilder] = None,
) -> BaseSTTProvider:
    """
    Create the configured speech-to-text provider.

    Global voice and speech-to-text functionality
    must both be enabled.

    Faster Whisper is the default speech recognition
    provider when no trusted builder is supplied.

    Provider initialization remains lazy. Creating
    the provider does not load the speech engine,
    download model files or perform transcription.

    Explicit trusted builders remain supported for
    dependency injection and isolated testing.
    """

    resolved = _resolve_configuration(
        configuration,
    )

    _require_voice_feature(
        resolved,
        feature="stt",
    )

    provider_name = resolved.voice_stt_provider

    if provider_name not in SUPPORTED_STT_PROVIDERS:

        raise VoiceConfigurationError()

    if builder is None:

        def default_builder(provider_configuration: Settings):

            if provider_name == "faster_whisper":
                from app.services.voice_providers.faster_whisper_provider import (
                    build_faster_whisper_provider,
                )
                return build_faster_whisper_provider(provider_configuration)

            if provider_name == "indicconformer":
                from app.services.voice_providers.indicconformer_provider import (
                    build_indicconformer_provider,
                )
                return build_indicconformer_provider(provider_configuration)

            if provider_name == "multilingual":
                from app.services.voice_providers.multilingual_provider import (
                    build_multilingual_provider,
                )
                return build_multilingual_provider(provider_configuration)

            raise VoiceConfigurationError()

        builder = default_builder

    return _initialize_provider(
        configuration=resolved,
        builder=builder,
        expected_type=BaseSTTProvider,
        expected_name=provider_name,
    )

# --------------------------------------------------
# TEXT-TO-SPEECH PROVIDER FACTORY
# --------------------------------------------------


def create_tts_provider(
    configuration: Optional[Settings] = None,
    *,
    builder: Optional[TTSProviderBuilder] = None,
) -> BaseTTSProvider:
    """
    Create a compatible text-to-speech provider.

    Global voice and text-to-speech functionality
    must both be enabled.

    The returned provider must implement BaseTTSProvider.

    A trusted builder is required until a concrete
    speech synthesis engine has been selected and
    configured.

    No default or fallback TTS engine is initialized.
    """

    resolved = _resolve_configuration(
        configuration,
    )

    _require_voice_feature(
        resolved,
        feature="tts",
    )

    return _initialize_provider(
        configuration=resolved,
        builder=builder,
        expected_type=BaseTTSProvider,
    )

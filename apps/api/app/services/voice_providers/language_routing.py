"""Deterministic speech recognition routing policy."""

from dataclasses import dataclass

from app.core.voice_exceptions import VoiceRequestError


@dataclass(frozen=True)
class STTLanguageRoute:
    language: str
    provider: str
    model: str


def resolve_explicit_language_route(
    language: str,
) -> STTLanguageRoute:
    """Resolve an explicit language without guessing."""

    if type(language) is not str:
        raise VoiceRequestError()

    if language == "en":
        return STTLanguageRoute(
            language="en",
            provider="faster_whisper",
            model="base",
        )

    if language in ("te", "hi"):
        return STTLanguageRoute(
            language=language,
            provider="indicconformer",
            model="indicconformer-int8",
        )

    raise VoiceRequestError()

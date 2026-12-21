"""Functional and security tests for local IndicConformer STT."""

import hashlib
import io
import threading
import time
import wave

from types import SimpleNamespace

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceRequestError,
    VoiceResponseError,
    VoiceProviderError,
    VoiceNoSpeechError,
    VoiceResourceBusyError,
    VoiceTimeoutError,
)

from app.schemas.voice import STTRequest, STTResponse

from app.services.audio_validation import validate_wav_audio

from app.services.voice_deadline_context import (
    voice_deadline_context,
)

from app.services.voice_providers.indicconformer_provider import (
    IndicConformerSTTProvider,
)


TEXTS = {
    "te": "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02",
    "hi": "\u0928\u092e\u0938\u094d\u0924\u0947",
}


@pytest.fixture
def configuration():

    return Settings.model_validate({
        **settings.model_dump(),
        "voice_enabled": True,
        "voice_stt_enabled": True,
        "voice_tts_enabled": False,
        "voice_stt_provider": "indicconformer",
        "voice_stt_model": "indicconformer-int8",
        "voice_stt_device": "cpu",
        "voice_stt_compute_type": "int8",
        "voice_sample_rate": 16000,
        "voice_max_concurrent_requests": 1,
        "voice_stt_timeout_seconds": 60,
    })


def make_audio(
    sample_rate=16000,
    channels=1,
    width=2,
):

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(sample_rate)

        sample = (
            b"\x00\x20"
            if width == 2
            else b"\x90" * width
        )

        audio.writeframes(
            sample * channels * sample_rate
        )

    return buffer.getvalue()


@pytest.fixture
def audio_data():

    return make_audio()


@pytest.fixture
def metadata(configuration, audio_data):

    return validate_wav_audio(
        audio_data,
        configuration=configuration,
    )


class FakeStream:

    def __init__(self, text):

        self.result = SimpleNamespace(text=text)
        self.samples = None

    def accept_waveform(self, sample_rate, samples):

        assert sample_rate == 16000

        self.samples = samples


class FakeRecognizer:

    def __init__(self, text, decode_hook=None):

        self.text = text
        self.decode_hook = decode_hook
        self.streams = []

    def create_stream(self):

        stream = FakeStream(self.text)

        self.streams.append(stream)

        return stream

    def decode_stream(self, stream):

        if self.decode_hook is not None:
            self.decode_hook()


def request_for(audio_data, language="te", **changes):

    return STTRequest(
        **{
            "audio_data": audio_data,
            "audio_format": "wav",
            "language": language,
            "include_timestamps": False,
            **changes,
        }
    )


@pytest.mark.parametrize("language", ["te", "hi"])
def test_successful_transcription(
    configuration,
    audio_data,
    metadata,
    language,
):

    recognizer = FakeRecognizer(TEXTS[language])

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: recognizer,
    )

    response = provider.transcribe(
        request_for(audio_data, language),
        audio_metadata=metadata,
    )

    assert isinstance(response, STTResponse)
    assert response.text == TEXTS[language]
    assert response.language == language
    assert response.provider == "indicconformer"
    assert response.model == "indicconformer-int8"
    assert response.audio_metadata == metadata
    assert response.language_probability is None
    assert response.processing_seconds >= 0
    assert response.segments == []

    samples = recognizer.streams[0].samples

    assert str(samples.dtype) == "float32"
    assert len(samples) == 16000
    assert float(samples[0]) == 0.25


def test_lazy_loading_and_language_switching(
    configuration,
    audio_data,
    metadata,
):

    loads = []

    def loader(language):

        loads.append(language)

        return FakeRecognizer(TEXTS[language])

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=loader,
    )

    assert loads == []
    assert provider._model is None

    for language in ("te", "te", "hi", "hi", "te"):

        provider.transcribe(
            request_for(audio_data, language),
            audio_metadata=metadata,
        )

    assert loads == ["te", "hi", "te"]


@pytest.mark.parametrize("language", ["en", None])
def test_unsupported_language_rejected(
    configuration,
    audio_data,
    metadata,
    language,
):

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: pytest.fail(
            "Model must not load"
        ),
    )

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            request_for(audio_data, language),
            audio_metadata=metadata,
        )


def test_timestamp_request_rejected(
    configuration,
    audio_data,
    metadata,
):

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: pytest.fail(
            "Model must not load"
        ),
    )

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            request_for(
                audio_data,
                include_timestamps=True,
            ),
            audio_metadata=metadata,
        )


@pytest.mark.parametrize(
    "sample_rate,channels,width",
    [
        (8000, 1, 2),
        (48000, 1, 2),
        (16000, 2, 2),
        (16000, 1, 1),
        (16000, 1, 3),
        (16000, 1, 4),
    ],
)
def test_unsupported_audio_format(
    configuration,
    sample_rate,
    channels,
    width,
):

    audio = make_audio(
        sample_rate,
        channels,
        width,
    )

    metadata = validate_wav_audio(
        audio,
        configuration=configuration,
    )

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: pytest.fail(
            "Model must not load"
        ),
    )

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            request_for(audio),
            audio_metadata=metadata,
        )


def test_metadata_mismatch_rejected(
    configuration,
    audio_data,
):

    different_audio = make_audio(channels=2)

    different_metadata = validate_wav_audio(
        different_audio,
        configuration=configuration,
    )

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: pytest.fail(
            "Model must not load"
        ),
    )

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            request_for(audio_data),
            audio_metadata=different_metadata,
        )


@pytest.mark.parametrize(
    "text",
    ["", " ", "...", "???", "\u200b"],
)
def test_no_speech_rejected(
    configuration,
    audio_data,
    metadata,
    text,
):

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: FakeRecognizer(text),
    )

    with pytest.raises(VoiceNoSpeechError):

        provider.transcribe(
            request_for(audio_data),
            audio_metadata=metadata,
        )


@pytest.mark.parametrize(
    "text",
    [None, 123, [], {}, b"hello"],
)
def test_invalid_native_response_rejected(
    configuration,
    audio_data,
    metadata,
    text,
):

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: FakeRecognizer(text),
    )

    with pytest.raises(VoiceResponseError):

        provider.transcribe(
            request_for(audio_data),
            audio_metadata=metadata,
        )


def test_oversized_transcription_rejected(
    configuration,
    audio_data,
    metadata,
):

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: FakeRecognizer(
            "a" * 20001
        ),
    )

    with pytest.raises(VoiceResponseError):

        provider.transcribe(
            request_for(audio_data),
            audio_metadata=metadata,
        )


@pytest.mark.parametrize(
    "failure",
    ["missing", "size", "hash"],
)
def test_model_integrity_failure(tmp_path, failure):

    path = tmp_path / "model.onnx"

    original = b"trusted-model-fixture"

    expected_hash = hashlib.sha256(
        original
    ).hexdigest()

    expected_size = len(original)

    if failure == "size":

        path.write_bytes(original + b"x")

    elif failure == "hash":

        path.write_bytes(b"x" * expected_size)

    with voice_deadline_context.activate(
        timeout_seconds=60,
    ):

        with pytest.raises(VoiceConfigurationError):

            IndicConformerSTTProvider._verify_file(
                path,
                expected_hash,
                expected_size,
            )


def test_valid_model_integrity(tmp_path):

    path = tmp_path / "model.onnx"

    content = b"trusted-model-fixture"

    path.write_bytes(content)

    with voice_deadline_context.activate(
        timeout_seconds=60,
    ):

        IndicConformerSTTProvider._verify_file(
            path,
            hashlib.sha256(content).hexdigest(),
            len(content),
        )


def test_invalid_model_contract(
    configuration,
    audio_data,
    metadata,
):

    loads = []

    def invalid_loader(language):
        loads.append(language)
        return object()

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=invalid_loader,
    )

    with pytest.raises(VoiceConfigurationError):

        provider.transcribe(
            request_for(audio_data),
            audio_metadata=metadata,
        )

    assert loads == ["te"]
    assert provider._model is None
    assert provider._model_language is None


def test_model_loading_failure_is_sanitized_and_recoverable(
    configuration,
    audio_data,
    metadata,
):

    attempts = []

    def loader(language):

        attempts.append(language)

        if len(attempts) == 1:

            raise RuntimeError(
                "PRIVATE_MODEL_PATH_SECRET"
            )

        return FakeRecognizer(TEXTS[language])

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=loader,
    )

    with pytest.raises(VoiceProviderError) as captured:

        provider.transcribe(
            request_for(audio_data),
            audio_metadata=metadata,
        )

    assert "PRIVATE_MODEL_PATH_SECRET" not in str(
        captured.value
    )

    assert provider._model is None

    response = provider.transcribe(
        request_for(audio_data),
        audio_metadata=metadata,
    )

    assert response.text == TEXTS["te"]
    assert len(attempts) == 2


def test_decode_failure_and_request_recovery(
    configuration,
    audio_data,
    metadata,
):

    attempts = []

    def decode_hook():

        attempts.append(True)

        if len(attempts) == 1:

            raise RuntimeError(
                "PRIVATE_TRANSCRIPTION_SECRET"
            )

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: FakeRecognizer(
            TEXTS["te"],
            decode_hook,
        ),
    )

    with pytest.raises(VoiceProviderError) as captured:

        provider.transcribe(
            request_for(audio_data),
            audio_metadata=metadata,
        )

    assert "PRIVATE_TRANSCRIPTION_SECRET" not in str(
        captured.value
    )

    response = provider.transcribe(
        request_for(audio_data),
        audio_metadata=metadata,
    )

    assert response.text == TEXTS["te"]


@pytest.mark.parametrize("shared_provider", [True, False])
def test_concurrent_request_rejected(
    configuration,
    audio_data,
    metadata,
    shared_provider,
):

    entered = threading.Event()
    release = threading.Event()

    errors = []

    def decode_hook():

        entered.set()

        if not release.wait(timeout=10):

            raise RuntimeError("Test synchronization failed")

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: FakeRecognizer(
            TEXTS["te"],
            decode_hook,
        ),
    )

    competitor = (
        provider
        if shared_provider
        else IndicConformerSTTProvider(
            configuration,
            model_loader=lambda _: FakeRecognizer(
                TEXTS["te"]
            ),
        )
    )

    def worker():

        try:

            provider.transcribe(
                request_for(audio_data),
                audio_metadata=metadata,
            )

        except Exception as error:

            errors.append(error)

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )

    thread.start()

    try:

        assert entered.wait(timeout=5)

        with pytest.raises(VoiceResourceBusyError):

            competitor.transcribe(
                request_for(audio_data),
                audio_metadata=metadata,
            )

    finally:

        release.set()
        thread.join(timeout=10)

    assert not thread.is_alive()
    assert errors == []

    response = competitor.transcribe(
        request_for(audio_data),
        audio_metadata=metadata,
    )

    assert response.text == TEXTS["te"]


def test_inherited_deadline_enforced(
    configuration,
    audio_data,
    metadata,
):

    def decode_hook():

        time.sleep(0.15)

    provider = IndicConformerSTTProvider(
        configuration,
        model_loader=lambda _: FakeRecognizer(
            TEXTS["te"],
            decode_hook,
        ),
    )

    with pytest.raises(VoiceTimeoutError):

        with voice_deadline_context.activate(
            timeout_seconds=0.1,
        ):

            with pytest.raises(VoiceTimeoutError):

                provider.transcribe(
                    request_for(audio_data),
                    audio_metadata=metadata,
                )

    response = provider.transcribe(
        request_for(audio_data),
        audio_metadata=metadata,
    )

    assert response.text == TEXTS["te"]

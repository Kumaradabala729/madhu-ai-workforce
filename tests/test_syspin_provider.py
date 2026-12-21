"""Exercise the offline TTS boundary without network, trained weights or a live worker."""

import hashlib
import io
import sys
import traceback
import wave
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from app.core.config import settings
from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceDisabledError,
    VoiceProviderError,
    VoiceRequestError,
    VoiceResourceBusyError,
    VoiceResponseError,
    VoiceTimeoutError,
)
from app.schemas.voice import TTSRequest
from app.services.voice_deadline_context import voice_deadline_context
from app.services.voice_providers import create_tts_provider
from app.services.voice_providers import syspin_provider as provider
from app.services.voice_runtime import voice_runtime


def configuration(**overrides):
    values = dict(voice_enabled=True, voice_tts_enabled=True, voice_stt_enabled=False,
                  voice_sample_rate=16000, voice_max_concurrent_requests=1)
    return settings.model_copy(update={**values, **overrides})


def create(**overrides):
    return create_tts_provider(configuration(**overrides), builder=provider.build_syspin_provider)


@pytest.fixture
def engine(monkeypatch):
    import numpy as np

    session = Mock()
    session.run.return_value = [np.full((1, 1, 2205), 0.2, dtype=np.float32)]
    load = Mock(return_value=session)
    monkeypatch.setattr(provider, "_load_session", load)
    alphabet = {"<BLNK>": 9, "a": 1, " ": 2, "b": 3, "మ": 4, "ह": 5, ".": 6, "0": 7}
    monkeypatch.setattr(provider, "_tokens", lambda _: alphabet)
    # The API test environment has NumPy but no media codec.
    monkeypatch.setattr(provider, "_convert", lambda samples, rate: b"\x00\x10" * (rate // 10))
    return load


def test_factory_remains_opt_in_and_lazy(monkeypatch):
    for dependency in ("onnxruntime", "av"):
        monkeypatch.setitem(sys.modules, dependency, None)
    monkeypatch.setattr(provider, "_verified_bytes", lambda *args: pytest.fail("eager file access"))
    with pytest.raises(VoiceDisabledError):
        create(voice_enabled=False, voice_tts_enabled=False)
    with pytest.raises(VoiceDisabledError):
        create(voice_tts_enabled=False)
    with pytest.raises(VoiceConfigurationError):
        create_tts_provider(configuration())
    with pytest.raises(VoiceConfigurationError):
        create(voice_max_concurrent_requests=2)
    assert create().provider_name == "syspin"


@pytest.mark.parametrize("language,text,selection,expected", [
    ("te", "మ", None, "syspin-te-female"),
    ("te", "మ", "syspin-te-male", "syspin-te-male"),
    ("hi", "ह", None, "syspin-hi-female"),
    ("en", "A b", None, "syspin-en-female"),
])
def test_language_mapping_wav_and_privacy(engine, language, text, selection, expected):
    tts = create()
    response = tts.synthesize(TTSRequest(text=text, language=language, voice=selection))
    assert response.voice == expected and response.language == language
    assert response.model == "syspin-vits" and response.provider == "syspin"
    engine.assert_called_once_with(provider._VOICES[expected])
    assert response.audio_metadata.size_bytes == len(response.audio_data)
    assert response.audio_metadata.duration_seconds == pytest.approx(0.1)
    assert "audio_data" not in response.model_dump()
    assert "RIFF" not in repr(response)
    with wave.open(io.BytesIO(response.audio_data), "rb") as audio:
        assert audio.getparams()[:4] == (1, 2, 16000, 1600)


def test_blank_insertion_rate_and_cache_lifetime(engine):
    tts = create(voice_tts_speaking_rate=0.8)
    tts.synthesize(TTSRequest(text="A b"))
    feeds = engine.return_value.run.call_args.args[1]
    assert feeds["input"].tolist() == [[9, 1, 9, 2, 9, 3, 9]]
    assert feeds["input_lengths"].tolist() == [7]
    assert feeds["scales"][1] == pytest.approx(1.25)
    tts.synthesize(TTSRequest(text="a", speaking_rate=2))
    assert engine.return_value.run.call_args.args[1]["scales"][1] == pytest.approx(0.5)
    assert engine.call_count == 1
    tts.synthesize(TTSRequest(text="మ", language="te"))
    tts.synthesize(TTSRequest(text="b"))
    assert engine.call_count == 3


@pytest.mark.parametrize("values", [
    {"text": "a0"}, {"text": "a\u200e"}, {"text": "a\n"}, {"text": "..."},
    {"text": "మa", "language": "te"}, {"text": "म", "language": "te"},
    {"text": "a", "voice": "syspin-te-male"}, {"text": "a", "voice": "../../secret"},
    {"text": "a", "voice": ""}, {"text": "a", "language": "auto"},
    {"text": "a", "audio_format": "mp3"}, {"text": "a", "sample_rate": 8000},
    {"text": "a", "speaking_rate": float("nan")}, {"text": "a", "speaking_rate": True},
    {"text": "a" * 241}, {"text": "a\x00b"},
])
def test_unchecked_requests_do_not_load_models(engine, values):
    request = TTSRequest.model_construct(**values)
    with pytest.raises(VoiceRequestError):
        create().synthesize(request)
    engine.assert_not_called()


def test_configured_limit_and_type_checks(engine):
    tts = create(voice_tts_max_text_length=1)
    for request in (TTSRequest(text="aa"), {"text": "a"}, None):
        with pytest.raises(VoiceRequestError):
            tts.synthesize(request)
    engine.assert_not_called()


def test_file_integrity_and_space_token(tmp_path, monkeypatch):
    tokens = b"<BLNK> 9\n  2\na 1\n"
    digest = hashlib.sha256(tokens).hexdigest()
    voice = provider._Voice("en", "test", 1, "0" * 64, len(tokens), digest)
    monkeypatch.setattr(provider, "_MODELS", tmp_path)
    folder = tmp_path / voice.folder
    folder.mkdir()
    path = folder / "tokens.txt"
    for data in (None, tokens[:-1], tokens[:-1] + b"x"):
        if data is not None:
            path.write_bytes(data)
        with pytest.raises(VoiceConfigurationError):
            provider._tokens(voice)
    path.write_bytes(tokens)
    assert provider._tokens(voice)[" "] == 2
    (folder / "model.onnx").write_bytes(b"x")
    with pytest.raises(VoiceConfigurationError):
        provider._load_session(voice)


@pytest.mark.parametrize("value", [0, float("inf"), float("nan"), -1.5, 1.1])
def test_invalid_native_samples(engine, value):
    engine.return_value.run.return_value[0].fill(value)
    with pytest.raises(VoiceResponseError):
        create().synthesize(TTSRequest(text="a"))


def test_malformed_native_or_converted_output(engine, monkeypatch):
    import numpy as np

    tts = create(voice_max_audio_duration_seconds=1)
    for outputs in ([], [None], [np.ones(1)], [np.ones((1, 2, 1), dtype=np.float32)],
                    [np.ones((1, 1, 22051), dtype=np.float32)]):
        engine.return_value.run.return_value = outputs
        with pytest.raises(VoiceResponseError):
            tts.synthesize(TTSRequest(text="a"))
    engine.return_value.run.return_value = [np.ones((1, 1, 2205), dtype=np.float32)]
    for pcm in (b"", bytes(3200), b"x"*3199, b"x"*3100):
        monkeypatch.setattr(provider, "_convert", lambda *args: pcm)
        with pytest.raises(VoiceResponseError):
            tts.synthesize(TTSRequest(text="a"))
    monkeypatch.setattr(provider, "_wav", lambda *args: b"bad wav")
    with pytest.raises(VoiceResponseError):
        tts.synthesize(TTSRequest(text="a"))


def test_byte_budget_before_resampling(engine, monkeypatch):
    monkeypatch.setattr(provider, "_convert", lambda *args: pytest.fail("too large"))
    with pytest.raises(VoiceResponseError):
        create(voice_max_audio_bytes=1024).synthesize(TTSRequest(text="b"))


def test_runtime_rejects_parallel_synthesis(engine):
    tts = create()
    with voice_runtime.acquire(), ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(VoiceResourceBusyError):
            pool.submit(tts.synthesize, TTSRequest(text="a")).result(timeout=5)
    engine.assert_not_called()
    assert tts.synthesize(TTSRequest(text="a")).audio_data


def test_sanitization_and_slot_release(engine):
    tts = create()
    engine.side_effect = RuntimeError("private-input-and-path")
    with pytest.raises(VoiceProviderError):
        try:
            tts.synthesize(TTSRequest(text="a"))
        except VoiceProviderError:
            assert "private-input-and-path" not in traceback.format_exc()
            raise
    assert not voice_runtime.is_busy and not voice_deadline_context.is_active
    engine.side_effect = None
    assert tts.synthesize(TTSRequest(text="a")).audio_data


def test_deadline_checked_after_inference(engine, monkeypatch):
    tts = create()
    def expire(*args):
        monkeypatch.setattr(voice_deadline_context, "checkpoint", Mock(side_effect=VoiceTimeoutError))
        return []
    engine.return_value.run.side_effect = expire
    with pytest.raises(VoiceTimeoutError):
        tts.synthesize(TTSRequest(text="a"))
    assert not voice_runtime.is_busy and not voice_deadline_context.is_active

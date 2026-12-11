"""Phase 0 tests: config.py STT/window defaults and stt-server.py backends (100% offline)."""

import base64
import importlib.util
import io
import sys
import types
import wave
from pathlib import Path

import numpy as np
import pytest

import config
from control_panel import settings

STT_SERVER_PATH = Path(__file__).resolve().parent.parent / "src" / "stt-server.py"


def _make_wav_b64(samples: np.ndarray, sample_rate: int = 16000) -> str:
    """Encode float32 mono or stereo array to base64 PCM-16 WAV using stdlib wave."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _install_soundfile_fallback(monkeypatch):
    """Provide a stdlib-wave soundfile stub only if soundfile is unavailable."""
    try:
        import soundfile  # noqa: F401
        return
    except ImportError:
        pass

    sf_stub = types.ModuleType("soundfile")

    def _read(file_obj, dtype="float32"):
        with wave.open(file_obj, "rb") as wf:
            ch = wf.getnchannels()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch)
        return arr, sr

    def _write(file_obj, data, samplerate, format="wav"):
        pcm = (np.clip(data, -1.0, 1.0) * 32767.0).astype(np.int16)
        ch = 1 if pcm.ndim == 1 else pcm.shape[1]
        with wave.open(file_obj, "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(2)
            wf.setframerate(samplerate)
            wf.writeframes(pcm.tobytes())

    sf_stub.read = _read
    sf_stub.write = _write
    monkeypatch.setitem(sys.modules, "soundfile", sf_stub)


def _load_stt_server(monkeypatch):
    """Load src/stt-server.py cleanly offline with hardware/heavy imports stubbed."""
    for mod_name in ("sounddevice", "pyaudio"):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))

    if "torch" not in sys.modules:
        torch_stub = types.ModuleType("torch")
        torch_stub.from_numpy = lambda x: x
        monkeypatch.setitem(sys.modules, "torch", torch_stub)

    if "silero_vad" not in sys.modules:
        vad_stub = types.ModuleType("silero_vad")
        vad_stub.load_silero_vad = lambda *a, **k: None
        vad_stub.VADIterator = object
        monkeypatch.setitem(sys.modules, "silero_vad", vad_stub)

    if "scipy" not in sys.modules:
        scipy_stub = types.ModuleType("scipy")
        sig_stub = types.ModuleType("scipy.signal")
        sig_stub.butter = lambda *a, **k: np.zeros((1, 6))
        sig_stub.sosfilt = lambda sos, x, zi=None: (x, zi)
        sig_stub.iirfilter = lambda *a, **k: np.zeros((1, 6))
        scipy_stub.signal = sig_stub
        monkeypatch.setitem(sys.modules, "scipy", scipy_stub)
        monkeypatch.setitem(sys.modules, "scipy.signal", sig_stub)

    _install_soundfile_fallback(monkeypatch)

    spec = importlib.util.spec_from_file_location("stt_server_under_test", STT_SERVER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ─── Config & settings discovery ──────────────────────────

def test_config_phase0_and_settle_defaults():
    assert config.STT_BACKENDS == ("faster_whisper", "llamacpp")
    assert config.STT_BACKEND == "faster_whisper"
    assert config.STT_WHISPER_MODEL == "small.en"
    assert config.STT_WHISPER_DEVICE == "cpu"
    assert config.WINDOW_SPEECH_SETTLE_S == 1.2


@pytest.mark.parametrize("raw_backend,expected", [
    ("", "faster_whisper"),
    ("FASTER_WHISPER", "faster_whisper"),
    ("unknown_backend", "faster_whisper"),
    ("llamacpp", "llamacpp"),
])
def test_config_reload_stt_backend_and_blank_settle(monkeypatch, raw_backend, expected):
    import importlib
    try:
        monkeypatch.setenv("STT_BACKEND", raw_backend)
        monkeypatch.setenv("WINDOW_SPEECH_SETTLE_S", "")
        reloaded = importlib.reload(config)
        assert reloaded.STT_BACKEND == expected
        assert reloaded.WINDOW_SPEECH_SETTLE_S == 1.2
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_control_panel_settings_discovers_new_config_keys():
    defaults = settings.config_defaults()
    assert defaults["STT_BACKEND"] == {"default": "faster_whisper", "type": "str", "comment": defaults["STT_BACKEND"]["comment"]}
    assert defaults["STT_WHISPER_MODEL"]["default"] == "small.en"
    assert defaults["STT_WHISPER_MODEL"]["type"] == "str"
    assert defaults["STT_WHISPER_DEVICE"]["default"] == "cpu"
    assert defaults["STT_WHISPER_DEVICE"]["type"] == "str"
    assert defaults["WINDOW_SPEECH_SETTLE_S"]["default"] == "1.2"
    assert defaults["WINDOW_SPEECH_SETTLE_S"]["type"] == "float"

    assert settings.classify("STT_BACKEND")[0] == "Audio devices"
    assert settings.classify("STT_WHISPER_MODEL")[0] == "Audio devices"
    assert settings.classify("STT_WHISPER_DEVICE")[0] == "Audio devices"
    assert settings.classify("WINDOW_SPEECH_SETTLE_S")[0] == "Window policy"


# ─── faster-whisper backend ───────────────────────────────

def _install_fake_whisper(monkeypatch, segments_or_fn, init_error=None):
    init_calls = []
    transcribe_calls = []

    class FakeSegment:
        def __init__(self, text):
            self.text = text

    class FakeWhisperModel:
        def __init__(self, model_size, device="cpu", compute_type="int8"):
            init_calls.append((model_size, device, compute_type))
            if init_error is not None:
                raise init_error

        def transcribe(self, audio, **kwargs):
            transcribe_calls.append((audio, kwargs))
            res = segments_or_fn(audio, kwargs) if callable(segments_or_fn) else segments_or_fn
            return iter(FakeSegment(t) for t in res), None

    fw_stub = types.ModuleType("faster_whisper")
    fw_stub.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fw_stub)
    return init_calls, transcribe_calls


def test_whisper_compute_type(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    assert stt._whisper_compute_type("cpu") == "int8"
    assert stt._whisper_compute_type("cuda") == "float16"
    assert stt._whisper_compute_type("auto") == "default"


def test_transcribe_audio_uses_faster_whisper_and_never_posts_to_llama(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    init_calls, transcribe_calls = _install_fake_whisper(monkeypatch, [" hello ", " world "])

    def forbid_post(*a, **k):
        raise AssertionError("requests.post must not be called when STT_BACKEND=faster_whisper")

    monkeypatch.setattr(stt.requests, "post", forbid_post)
    audio = np.linspace(-0.2, 0.2, 16000, dtype=np.float32)

    assert stt.transcribe_audio(audio) == "hello world"
    assert stt.transcribe_audio(audio) == "hello world"
    assert init_calls == [("small.en", "cpu", "int8")]
    assert len(transcribe_calls) == 2
    sent_audio, kwargs = transcribe_calls[0]
    assert sent_audio.dtype == np.float32 and sent_audio.ndim == 1 and len(sent_audio) == 16000
    assert kwargs["language"] == "en"
    assert kwargs["vad_filter"] is False
    assert kwargs["beam_size"] == 1
    assert kwargs["condition_on_previous_text"] is False


def test_transcribe_base64_wav_mono_stereo_and_resample(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    _, transcribe_calls = _install_fake_whisper(monkeypatch, ["testing wav"])
    monkeypatch.setattr(stt.requests, "post", lambda *a, **k: pytest.fail("unexpected HTTP POST"))

    mono_16k = np.zeros(8000, dtype=np.float32)
    assert stt.transcribe(_make_wav_b64(mono_16k, 16000)) == "testing wav"
    assert len(transcribe_calls[-1][0]) == 8000

    stereo_48k = np.zeros((24000, 2), dtype=np.float32)
    assert stt.transcribe(_make_wav_b64(stereo_48k, 48000)) == "testing wav"
    resampled = transcribe_calls[-1][0]
    assert resampled.dtype == np.float32 and resampled.ndim == 1
    assert len(resampled) == 8000


@pytest.mark.parametrize("segments", [[], ["  "], ["a"]])
def test_faster_whisper_empty_or_short_transcript_returns_none(monkeypatch, segments):
    stt = _load_stt_server(monkeypatch)
    _install_fake_whisper(monkeypatch, segments)
    assert stt.transcribe_audio(np.zeros(4000, dtype=np.float32)) is None


def test_faster_whisper_empty_audio_and_bad_wav_return_none(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    _install_fake_whisper(monkeypatch, ["should not run"])
    assert stt.transcribe_audio(np.array([], dtype=np.float32)) is None
    assert stt.transcribe_whisper(None) is None
    assert stt.transcribe("not-valid-wav!!!") is None


def test_faster_whisper_load_and_transcribe_errors_return_none(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    _install_fake_whisper(monkeypatch, [], init_error=RuntimeError("model load failed"))
    assert stt.transcribe_audio(np.zeros(4000, dtype=np.float32)) is None

    def boom(audio, kwargs):
        raise RuntimeError("inference boom")

    stt._whisper_model = None
    _install_fake_whisper(monkeypatch, boom)
    assert stt.transcribe_audio(np.zeros(4000, dtype=np.float32)) is None


def test_faster_whisper_missing_module_returns_none(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    assert stt.transcribe_audio(np.zeros(4000, dtype=np.float32)) is None
    assert stt._whisper_model is None


def test_faster_whisper_mid_iteration_error_releases_lock_and_recovers(monkeypatch):
    stt = _load_stt_server(monkeypatch)

    class FakeSegment:
        def __init__(self, text):
            self.text = text

    class FlakyModel:
        def __init__(self, *a, **k):
            self.calls = 0

        def transcribe(self, audio, **kwargs):
            self.calls += 1
            if self.calls == 1:
                def broken_gen():
                    yield FakeSegment("partial")
                    raise RuntimeError("mid-iteration failure")
                return broken_gen(), None
            return iter([FakeSegment("recovered ok")]), None

    fw_stub = types.ModuleType("faster_whisper")
    fw_stub.WhisperModel = FlakyModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fw_stub)

    assert stt.transcribe_audio(np.zeros(4000, dtype=np.float32)) is None
    assert not stt._whisper_infer_lock.locked()
    assert stt.transcribe_audio(np.zeros(4000, dtype=np.float32)) == "recovered ok"


def test_transcribe_zero_frame_zero_sr_and_direct_stereo_whisper(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    _, transcribe_calls = _install_fake_whisper(monkeypatch, ["stereo downmix"])

    # Zero-frame WAV -> None
    empty_b64 = _make_wav_b64(np.zeros(0, dtype=np.float32), 16000)
    assert stt.transcribe(empty_b64) is None

    # sr == 0 from soundfile -> None cleanly
    valid_b64 = _make_wav_b64(np.zeros(160, dtype=np.float32), 16000)
    monkeypatch.setattr(stt.sf, "read", lambda *a, **k: (np.zeros(160, dtype=np.float32), 0))
    assert stt.transcribe(valid_b64) is None

    # 2D stereo array passed directly to transcribe_whisper() averages channels
    stereo = np.column_stack([
        np.full(1600, 0.4, dtype=np.float32),
        np.full(1600, 0.0, dtype=np.float32),
    ])
    assert stt.transcribe_whisper(stereo) == "stereo downmix"
    passed = transcribe_calls[-1][0]
    assert passed.shape == (1600,) and passed.dtype == np.float32
    assert np.allclose(passed, 0.2)


# ─── llamacpp fallback & --offload precedence ─────────────

def test_llamacpp_fallback_posts_to_stt_url(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    monkeypatch.setattr(stt, "STT_BACKEND", "llamacpp")
    posted = []

    class Resp:
        def __init__(self, code, data):
            self.status_code = code
            self._data = data

        def json(self):
            return self._data

    def fake_post(url, json=None, timeout=None):
        posted.append((url, json, timeout))
        return Resp(200, {"choices": [{"message": {"content": "  hello from llama  "}}]})

    monkeypatch.setattr(stt.requests, "post", fake_post)
    b64 = _make_wav_b64(np.zeros(1600, dtype=np.float32), 16000)

    assert stt.transcribe(b64) == "hello from llama"
    assert stt.transcribe_audio(np.zeros(1600, dtype=np.float32)) == "hello from llama"
    assert len(posted) == 2
    assert all(url == stt.STT_URL for url, _, _ in posted)

    monkeypatch.setattr(stt.requests, "post", lambda *a, **k: Resp(503, {}))
    assert stt.transcribe(b64) is None


def test_offload_url_takes_precedence_over_faster_whisper(monkeypatch):
    stt = _load_stt_server(monkeypatch)
    init_calls, _ = _install_fake_whisper(monkeypatch, ["should not use whisper"])
    monkeypatch.setattr(stt, "_offload_stt_url", "http://127.0.0.1:9999/stt")
    posted = []

    class Resp:
        status_code = 200

        def json(self):
            return {"text": "  offloaded transcript  "}

    def fake_post(url, json=None, timeout=None):
        posted.append((url, json))
        return Resp()

    monkeypatch.setattr(stt.requests, "post", fake_post)
    b64 = _make_wav_b64(np.zeros(1600, dtype=np.float32), 16000)

    assert stt.transcribe(b64) == "offloaded transcript"
    assert stt.transcribe_audio(np.zeros(1600, dtype=np.float32)) == "offloaded transcript"
    assert init_calls == []
    assert [u for u, _ in posted] == ["http://127.0.0.1:9999/stt", "http://127.0.0.1:9999/stt"]

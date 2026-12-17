"""Session fixtures: tiny generated audio files under ``tests/data/`` (gitignored)."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

DATA_DIR = Path(__file__).parent / "data"


def _sine(seconds: float, sample_rate: int) -> np.ndarray:
    """Return a 440 Hz sine wave as float32 mono samples."""
    t = np.arange(int(seconds * sample_rate), dtype=np.float64) / sample_rate
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _write_wav(name: str, data: np.ndarray, sample_rate: int) -> Path:
    """Write ``data`` to ``tests/data/<name>`` as PCM16 WAV and return its path."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / name
    sf.write(path, data, sample_rate, subtype="PCM_16")
    return path


@pytest.fixture(scope="session")
def wav_16k_mono_1s() -> Path:
    """1 s of 16 kHz mono audio."""
    return _write_wav("mono_16k_1s.wav", _sine(1.0, 16000), 16000)


@pytest.fixture(scope="session")
def wav_48k_stereo_2s() -> Path:
    """2 s of 48 kHz stereo audio (different signal in each channel)."""
    left = _sine(2.0, 48000)
    right = (0.25 * np.sin(2 * np.pi * 220 * np.arange(len(left)) / 48000)).astype(np.float32)
    return _write_wav("stereo_48k_2s.wav", np.column_stack([left, right]), 48000)


@pytest.fixture(scope="session")
def wav_16k_31s() -> Path:
    """31 s of 16 kHz mono audio (just over a 30 s limit)."""
    return _write_wav("mono_16k_31s.wav", _sine(31.0, 16000), 16000)


@pytest.fixture(scope="session")
def wav_empty() -> Path:
    """A valid WAV file containing zero frames."""
    return _write_wav("empty.wav", np.zeros(0, dtype=np.float32), 16000)


@pytest.fixture(scope="session")
def not_audio_txt() -> Path:
    """A text file masquerading as an upload."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "not_audio.txt"
    path.write_text("this is not audio\n", encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def fake_webm() -> Path:
    """Random bytes with a ``.webm`` suffix (not a real WebM container)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "fake.webm"
    path.write_bytes(np.random.default_rng(0).bytes(4096))
    return path

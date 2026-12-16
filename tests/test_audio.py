"""Tests for ``meltchat.audio.load_audio``."""

from pathlib import Path

import numpy as np
import pytest

from meltchat.audio import load_audio
from meltchat.backends.base import BackendInputError


def test_mono_16k_passthrough(wav_16k_mono_1s: Path) -> None:
    """16 kHz mono input passes through unchanged in shape, dtype and length."""
    a = load_audio(wav_16k_mono_1s, 16000, 30.0)
    assert a.dtype == np.float32 and a.ndim == 1 and len(a) == 16000


def test_stereo_48k_downmixed_and_resampled(wav_48k_stereo_2s: Path) -> None:
    """Stereo 48 kHz input is downmixed to mono and resampled to 16 kHz."""
    a = load_audio(wav_48k_stereo_2s, 16000, 30.0)
    assert a.ndim == 1 and abs(len(a) - 32000) <= 16


def test_over_limit_rejected_with_durations(wav_16k_31s: Path) -> None:
    """Audio longer than ``max_seconds`` is rejected, naming both durations."""
    with pytest.raises(BackendInputError, match=r"31(\.0)? s.*30(\.0)? s"):
        load_audio(wav_16k_31s, 16000, 30.0)


def test_no_limit_when_none(wav_16k_31s: Path) -> None:
    """``max_seconds=None`` disables the length limit."""
    assert len(load_audio(wav_16k_31s, 16000, None)) == 31 * 16000


@pytest.mark.parametrize("fixture", ["not_audio_txt", "fake_webm"])
def test_unreadable_rejected_with_filename(fixture: str, request: pytest.FixtureRequest) -> None:
    """Unreadable files are rejected with an error naming the file."""
    path = request.getfixturevalue(fixture)
    with pytest.raises(BackendInputError, match=Path(path).name):
        load_audio(path, 16000, 30.0)


def test_empty_rejected_with_filename(wav_empty: Path) -> None:
    """An empty (zero-frame) audio file is rejected, naming the file."""
    with pytest.raises(BackendInputError, match=Path(wav_empty).name):
        load_audio(wav_empty, 16000, 30.0)

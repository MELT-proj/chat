"""Loading user audio files to 1-D float32 mono at a target sample rate.

Gradio 6.33.1 microphone format (checked in the installed frontend under
``templates/frontend/assets/``): ``MultimodalTextbox``'s recorder captures with
the browser ``MediaRecorder`` (Chrome/Firefox: WebM/Opus, Safari: MP4/AAC),
then decodes that blob with ``decodeAudioData`` and re-encodes it as a genuine
16-bit PCM WAV (44.1 kHz mono, via the bundled RIFF/WAVE encoder) named
``audio.wav`` before uploading. Microphone clips therefore arrive here as real
WAVs that ``soundfile`` reads directly, with no conversion needed.

Uploaded files instead keep their original container, and libsndfile cannot
read WebM or MP4/M4A. Those fall back to an ``ffmpeg`` binary when one is on
``PATH`` (none on nyx; artemis has a spack ffmpeg 6.1.1 that is not on ``PATH``
by default) and are otherwise rejected with ``BackendInputError`` naming the
file -- audio is never silently dropped or truncated.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from meltchat.backends.base import BackendInputError

_SUPPORTED = "wav, flac, ogg, mp3"


def _could_not_read(name: str, detail: str) -> BackendInputError:
    """Build the rejection error for a file that could not be decoded."""
    return BackendInputError(f"could not read {name}: {detail} (supported: {_SUPPORTED})")


def _decode_with_ffmpeg(path: Path, cause: Exception) -> tuple[np.ndarray, int]:
    """Decode ``path`` to WAV via an ``ffmpeg`` binary, or raise ``BackendInputError``."""
    name = path.name
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise _could_not_read(name, f"{cause} and no ffmpeg is available for other formats") from cause
    with tempfile.TemporaryDirectory() as tmp:
        decoded = Path(tmp) / "decoded.wav"
        proc = subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(path), str(decoded)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not decoded.exists():
            detail = proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "ffmpeg failed"
            raise _could_not_read(name, detail)
        try:
            return sf.read(decoded, always_2d=True, dtype="float32")
        except (sf.LibsndfileError, RuntimeError, OSError) as e:
            raise _could_not_read(name, str(e)) from e


def load_audio(path: str | Path, sampling_rate: int, max_seconds: float | None) -> np.ndarray:
    """Load an audio file as 1-D float32 mono at ``sampling_rate``.

    Channels are downmixed by averaging and the result is resampled (soxr)
    when the file's sample rate differs from ``sampling_rate``. The length
    check runs before resampling, so an over-long upload is rejected without
    being resampled first.

    Raises:
        BackendInputError: If the file cannot be read (unreadable or
            unsupported format), is empty, or is longer than ``max_seconds``
            (when given). The message always names the file.
    """
    file_path = Path(path)
    name = file_path.name
    try:
        data, file_rate = sf.read(file_path, always_2d=True, dtype="float32")
    except (sf.LibsndfileError, RuntimeError, OSError) as e:
        data, file_rate = _decode_with_ffmpeg(file_path, e)

    if data.shape[0] == 0:
        raise BackendInputError(f"{name} is empty (no audio samples)")

    duration = data.shape[0] / file_rate
    if max_seconds is not None and duration > max_seconds:
        raise BackendInputError(
            f"{name} is {duration:g} s long, longer than the {max_seconds:g} s limit; "
            "please upload a shorter clip"
        )

    mono = data.mean(axis=1).astype(np.float32, copy=False)
    if file_rate != sampling_rate:
        mono = soxr.resample(mono, file_rate, sampling_rate).astype(np.float32, copy=False)
    return np.ascontiguousarray(mono, dtype=np.float32)

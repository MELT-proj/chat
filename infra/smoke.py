"""GPU smoke test for a meltchat profile: load, ASR, follow-up, seeded sampling.

Run it through SLURM on artemis, never directly on a login node (see
``infra/smoke.sbatch``)::

    sbatch infra/smoke.sbatch configs/models/fondue-55167.yaml

It loads the profile's backend, then runs three checks, printing each reply
and its timing:

1. one ASR turn on a short clip (``--audio PATH``, or the default clip below),
2. one follow-up turn ("Now translate it into Italian.") -- the earlier turn's
   audio is re-sent through ``backend.generate`` along with the follow-up,
3. the same seeded sampling request twice; the two replies must be identical
   (the script exits nonzero if they are not).

Default audio (no ``--audio``): the first entry of the first frozen-set
manifest that resolves, read from that entry's audio locator --
``/mnt/scratch-artemis/giuseppe/frozen/speechval-dev/librispeech-validation``
first, then the FLEURS ASR test set. Those locators are Shar directories
(``recording.*.tar`` archives), so the first ``.wav``/``.flac`` found under the
locator -- plain files if any, else the tar member named for that entry's
``cut_id`` (for the LibriSpeech default that is ``2277-149896-0000.flac``,
6.59 s, from ``recording.000000.tar``) -- is extracted and read via
``load_audio`` at the backend's sample rate and length limit. Nothing is
copied into the repo and over-long clips are rejected, never truncated.

``--help`` works without loading a model.
"""

import argparse
import json
import sys
import tarfile
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from meltchat.audio import load_audio
from meltchat.backends import load_backend
from meltchat.backends.base import Backend
from meltchat.config import generation_defaults, load_profile
from meltchat.conversation import GenerationParams, Turn

DEFAULT_PROFILE = "configs/models/fondue-55167.yaml"
_ASR_TEXT = "Transcribe the following English audio:"
_FOLLOW_UP_TEXT = "Now translate it into Italian."
_SEED = 42

# Frozen-set manifests tried, in order, for the default clip (see module
# docstring). Each manifest's first entry names its audio locator.
_FALLBACK_MANIFESTS: tuple[str, ...] = (
    "/mnt/scratch-artemis/giuseppe/frozen/speechval-dev/librispeech-validation/manifest.jsonl",
    "/mnt/scratch-artemis/giuseppe/frozen/speechval-test/fleurs24-asr-test/manifest.jsonl",
    "/mnt/scratch-artemis/giuseppe/frozen/speechval-dev/fleurs24-st-enx-dev/manifest.jsonl",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the smoke test."""
    parser = argparse.ArgumentParser(
        prog="smoke.py",
        description="Load a meltchat profile and run ASR/follow-up/seeded-sampling checks.",
    )
    parser.add_argument(
        "profile",
        nargs="?",
        default=DEFAULT_PROFILE,
        help=f"model profile YAML (default: {DEFAULT_PROFILE})",
    )
    parser.add_argument(
        "--audio",
        default=None,
        help="audio clip for the ASR turn (default: first clip from a frozen-set locator)",
    )
    return parser.parse_args(argv)


def _first_entry(manifest: Path) -> tuple[Path, str] | None:
    """Return ``(audio.dir locator, cut_id)`` of a manifest's first usable entry.

    ``cut_id`` is ``""`` when the entry does not carry one.
    """
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            return None
        audio = entry.get("audio")
        locator = audio.get("dir") if isinstance(audio, dict) else None
        if not (isinstance(locator, str) and locator):
            return None
        cut_id = entry.get("cut_id")
        return Path(locator), cut_id if isinstance(cut_id, str) else ""
    return None


def _first_plain_audio(root: Path) -> Path | None:
    """Return the first ``.wav``/``.flac`` file under ``root``, in sorted order."""
    for pattern in ("*.wav", "*.flac"):
        matches = sorted(root.rglob(pattern))
        if matches:
            return matches[0]
    return None


def _write_member(archive: tarfile.TarFile, member: tarfile.TarInfo) -> Path | None:
    """Write one tar member to a fresh temporary file the caller owns."""
    extracted = archive.extractfile(member)
    if extracted is None:
        return None
    suffix = Path(member.name).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(extracted.read())
        return Path(handle.name)


def _extract_tar_audio(root: Path, cut_id: str) -> Path | None:
    """Extract one audio member from the recording tars under ``root``.

    The member named for ``cut_id`` (the manifest's first entry) is preferred;
    otherwise the first audio member, in archive order, of the first tar.
    Tars are tried in sorted name order. The extracted file is a fresh
    temporary file the caller owns (and must clean up).
    """
    wanted = {f"{cut_id}.wav", f"{cut_id}.flac"} if cut_id else set()
    fallback: tuple[Path, str] | None = None
    for tar_path in sorted(root.glob("recording.*.tar")):
        try:
            with tarfile.open(tar_path) as archive:
                members = [
                    member
                    for member in archive.getmembers()
                    if member.isfile() and member.name.lower().endswith((".wav", ".flac"))
                ]
                chosen = next((member for member in members if Path(member.name).name in wanted), None)
                if chosen is not None:
                    return _write_member(archive, chosen)
                if fallback is None and members:
                    fallback = (tar_path, members[0].name)
        except (OSError, tarfile.TarError):
            continue
    if fallback is not None:
        tar_path, member_name = fallback
        try:
            with tarfile.open(tar_path) as archive:
                return _write_member(archive, archive.getmember(member_name))
        except (OSError, tarfile.TarError, KeyError):
            return None
    return None


def _find_default_audio() -> tuple[Path, bool]:
    """Return ``(path, is_extracted_temp)`` for the default smoke clip.

    Raises:
        FileNotFoundError: If no frozen-set locator yields an audio clip.
    """
    for manifest_text in _FALLBACK_MANIFESTS:
        manifest = Path(manifest_text)
        if not manifest.is_file():
            continue
        first = _first_entry(manifest)
        if first is None:
            continue
        locator, cut_id = first
        if not locator.is_dir():
            continue
        plain = _first_plain_audio(locator)
        if plain is not None:
            return plain, False
        extracted = _extract_tar_audio(locator, cut_id)
        if extracted is not None:
            return extracted, True
    joined = ", ".join(_FALLBACK_MANIFESTS)
    raise FileNotFoundError(
        f"no --audio given and no audio clip found under any frozen-set locator ({joined}); "
        "pass --audio PATH"
    )


def find_default_audio() -> Path:
    """Return the path of the default smoke clip (see the module docstring).

    Raises:
        FileNotFoundError: If no frozen-set locator yields an audio clip.
    """
    path, _is_extracted = _find_default_audio()
    return path


def _resolve_audio(audio_arg: str | None) -> tuple[Path, bool]:
    """Resolve ``--audio`` (or the default clip) to ``(path, is_extracted_temp)``.

    Raises:
        FileNotFoundError: If ``--audio`` names no file, or no default clip exists.
    """
    if audio_arg:
        path = Path(audio_arg)
        if not path.is_file():
            raise FileNotFoundError(f"--audio file not found: {path}")
        return path, False
    return _find_default_audio()


def _collect(backend: Backend, turns: list[Turn], params: GenerationParams) -> tuple[str, float]:
    """Run one ``backend.generate`` call; return ``(final_reply, seconds)``.

    Backends yield cumulative text, so the last chunk is the full reply (an
    empty iterator yields ``""``).
    """
    start = time.perf_counter()
    reply = ""
    for chunk in backend.generate(turns, params):
        reply = chunk
    return reply, time.perf_counter() - start


def _print_reply(label: str, reply: str, elapsed: float) -> None:
    """Print one check's reply and wall-clock timing."""
    print(f"--- {label} ({elapsed:.2f}s) ---", flush=True)
    print(reply if reply.strip() else "(empty reply)", flush=True)


def run_smoke(profile_path: str, audio_path: Path) -> int:
    """Load ``profile_path``'s backend and run the three smoke checks.

    Returns 0 when every check passes, 1 when the seeded-sampling replies
    differ. Raises on an empty ASR reply or any backend/load failure, which
    ``main`` reports as a failed smoke run.
    """
    overall_start = time.perf_counter()

    profile = load_profile(profile_path, None)
    params = generation_defaults(profile)

    load_start = time.perf_counter()
    backend = load_backend(profile["backend"], profile)
    print(f"backend: {backend.describe()} (loaded in {time.perf_counter() - load_start:.2f}s)", flush=True)

    audio_start = time.perf_counter()
    clip = load_audio(audio_path, backend.sampling_rate, backend.max_audio_seconds)
    duration = len(clip) / backend.sampling_rate
    print(
        f"audio: {audio_path} ({duration:.2f}s at {backend.sampling_rate} Hz, "
        f"loaded in {time.perf_counter() - audio_start:.2f}s)",
        flush=True,
    )
    if len(clip) == 0:
        raise RuntimeError(f"audio clip {audio_path} decoded to zero samples")

    # 1. ASR turn on the clip.
    asr_turns = [Turn(role="user", text=_ASR_TEXT, audio=[clip])]
    asr_reply, elapsed = _collect(backend, asr_turns, params)
    _print_reply("ASR turn", asr_reply, elapsed)
    if not asr_reply.strip():
        raise RuntimeError("ASR turn produced an empty reply")

    # 2. Follow-up turn; the first turn (and its audio) is sent again, in order.
    follow_up_turns = [
        *asr_turns,
        Turn(role="assistant", text=asr_reply),
        Turn(role="user", text=_FOLLOW_UP_TEXT),
    ]
    follow_up_reply, elapsed = _collect(backend, follow_up_turns, params)
    _print_reply("follow-up turn", follow_up_reply, elapsed)

    # 3. Seeded sampling twice on the ASR turn; the replies must be identical.
    seeded = replace(params, do_sample=True, seed=_SEED)
    seeded_first, elapsed_first = _collect(backend, asr_turns, seeded)
    _print_reply("seeded sampling (1/2)", seeded_first, elapsed_first)
    seeded_second, elapsed_second = _collect(backend, asr_turns, seeded)
    _print_reply("seeded sampling (2/2)", seeded_second, elapsed_second)
    if seeded_first != seeded_second:
        print("SMOKE FAILED: seeded sampling replies differ", file=sys.stderr, flush=True)
        return 1
    print("seeded replies identical", flush=True)

    print(f"SMOKE PASS in {time.perf_counter() - overall_start:.2f}s", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Resolve the audio, run the smoke checks, and clean up any extraction."""
    args = parse_args(argv)
    audio_path: Path | None = None
    extracted = False
    try:
        audio_path, extracted = _resolve_audio(args.audio)
        return run_smoke(args.profile, audio_path)
    except Exception as exc:  # noqa: BLE001 - a smoke run fails loudly but tidily
        print(f"SMOKE FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if extracted and audio_path is not None:
            audio_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())

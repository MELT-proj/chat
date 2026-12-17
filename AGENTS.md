# AGENTS.md — melt-chat

Guidance for code agents working in this repository. It follows the conventions
of the sibling `MELT-proj/training` and `MELT-proj/eval` repos; where they
differ, this file wins.

## What this is

A minimal Gradio chat app for talking to a MELT (Fondue) speech-LLM checkpoint
by text, microphone, or uploaded audio, over several turns, with adjustable
generation settings. It is an exploration tool, not a measurement tool —
numbers come from `melt-eval`.

Its model layer is family-neutral: new families (SMURF next) are added as one
module under `meltchat/backends/`, with no change to the UI.

## Layout

- `meltchat/__init__.py` — version only.
- `meltchat/conversation.py` — `Turn`, `GenerationParams`, `Preset`: family-neutral data types (no torch, no gradio).
- `meltchat/audio.py` — `load_audio(path, sampling_rate, max_seconds) -> np.ndarray`: load/resample/validate audio files to float32 mono.
- `meltchat/history.py` — Gradio chat history + new message → `list[Turn]`.
- `meltchat/backends/__init__.py` — `BACKENDS` registry (`name -> "module:Class"`), `load_backend()` with lazy imports.
- `meltchat/backends/base.py` — `Backend` abstract class, `BackendInputError`.
- `meltchat/backends/echo.py` — `EchoBackend`, a fake backend for UI dev and tests (no torch).
- `meltchat/backends/melt.py` — `MELTBackend` plus pure helpers (format reader, renderer, length check). The only family module that may import torch/transformers/`melt` at module scope.
- `meltchat/config.py` — `load_profile()`, `apply_overrides()`: model profile YAML loading and CLI override merging.
- `meltchat/shar.py` — direct indexed Shar reader (`SharLeaf`, `SharError`): reads cuts and recordings via `.idx` offsets, no lhotse/melteval.
- `meltchat/segments.py` — `SegmentLibrary`/`Segment`/`LoadedSegment`/`SegmentError`: local Shar stats/ASR parquet sampling and WAV extraction.
- `meltchat/app.py` — `build_app(backend, defaults) -> gr.ChatInterface`; knows only the `Backend` interface.
- `meltchat/__main__.py` — CLI; `find_free_port()`; `ready_message()`.
- `configs/models/` — one profile YAML per checkpoint worth keeping a name for (e.g. `fondue-55167.yaml`, `fondue-anneal-synth-67000.yaml`).
- `infra/` — `sites/artemis.sh`, `serve.sbatch`, `submit.sh`, `infra/smoke.sbatch`, `infra/smoke.py`: starting the app inside a SLURM GPU job on artemis.
- `tests/` — `conftest.py` (tiny generated wavs in `tests/data/`, not committed) and `test_*.py`.
- `docs/` — design notes worth reading before changing behaviour.

## Coding conventions

- `ruff` for style; line length 119.
- Type hints on every function signature; docstrings on public functions and classes.
- **Do not import from `typing`** — Python ≥3.10 builtins (`X | None`, `list[str]`, `dict[str, int]`) and `collections.abc` only.
- `uv`, not `pip`.
- Add tests to existing test files where one fits.
- Keep PRs focused and minimal.
- Python ≥ 3.10 syntax, run on 3.12.

## Things that are easy to get wrong here

- **One prompt path per family: a backend owns its rendering; `app.py` never builds a prompt.** `meltchat/` outside `meltchat/backends/melt.py` (and future family modules) must not import torch, transformers, or `melt` at module scope. `app.py` must not mention any family by name. If adding a family requires editing `app.py`, the seam is in the wrong place.
- **Prompt/format parity.** A checkpoint must be prompted in the format it was trained in. For MELT, the backend reads `apply_chat_template` and `audio_token` from the profile's `format_config`; that key is required, there is no default. Never default silently — a wrong format still produces fluent text. This has already been shipped as a bug once in melt-eval (training#58).
- **Never import `melteval`** — it pulls in `inspect_ai`.
- **Audio is never silently dropped or truncated.** 16 kHz mono float32; max 30 s per clip read from the feature extractor, never hard-coded in the backend. Longer clips are rejected with a visible message, never truncated. Audio the decoder can't read (`.webm`, `.m4a`, a non-audio upload) produces a visible message naming the problem, never a reply generated without the audio. An empty message (no text, no files) is refused visibly, and no empty user turn reaches the backend.
- **A failed generation must not leak its user message into the next turn.** If the backend raises `BackendInputError` for message 1, the next request's turns must not contain message 1's text or audio.
- **Earlier-turn audio is still sent, in order.** An audio clip in an earlier turn is sent on later turns, in order, alongside newer clips.
- **Long conversations can overflow the decoder's context.** That raises `BackendInputError` with a "clear the conversation" hint before generation, not an OOM or a silently truncated prompt.
- **Generation defaults:** `max_new_tokens=256, do_sample=False, temperature=0.7, top_p=0.9, top_k=50, repetition_penalty=1.0, num_beams=1, seed=None`.
- **Local segment rows must stay aligned with Shar.** The stats/ASR parquet row index is the global Shar cut index; the cut id must match across stats, ASR and the Shar cut manifest, or sampling fails visibly. Read only indexed, uncompressed leaves (no lhotse, no melteval), keep `app.py` free of family names, and stage extracted WAVs under `GRADIO_TEMP_DIR` on scratch — never under `$HOME`.
- **No `--share` flag.** The model is exposed only through an SSH tunnel. Server default host `127.0.0.1`; the SLURM job passes `--host 0.0.0.0`.
- **Disk.** Check `df -h /mnt/scratch-artemis` before building the venv or adding anything that writes sizeable data.

## Testing

```bash
$VENV/bin/python -m pytest -q   # CPU unit tests
$VENV/bin/ruff check .          # lint
```

where `$VENV` is `/mnt/scratch-artemis/giuseppe/venvs/melt-chat`. Provider
tests that load an actual checkpoint go through SLURM (GPU work — see below),
not through `pytest` on a GPU directly.

## Environment notes (artemis)

- Dev/test venv: `/mnt/scratch-artemis/giuseppe/venvs/melt-chat` (Python 3.12.9) — see README.md "Install". `melt` itself comes from `/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main` on `PYTHONPATH`, not from an installed package.
- **Never run anything on an artemis GPU directly — always go through a SLURM job (`sbatch`), never a bare `CUDA_VISIBLE_DEVICES=...` invocation on the workstation, even for a quick smoke test.** artemis is shared, and GPUs sit outside SLURM's accounting when used this way, invisible to everyone else scheduling against them. CPU-only work (unit tests, linting, CPU model load) is fine to run directly on nyx; anything that loads a model onto a GPU or touches a GPU is not.
- **Never write anything sizeable under `/mnt/home/giuseppe` (`$HOME`).** It is synced via GlusterFS, so large or frequently-changing files there both eat a home quota and generate sync churn. Venvs, logs, Gradio temp files and caches belong under `/mnt/scratch-artemis/giuseppe/...` — the repo checkout itself (source only) is the one thing that belongs in `$HOME`. Check `df -h /mnt/scratch-artemis` before building the venv; stop and report if under 50 GB free.

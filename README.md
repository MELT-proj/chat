# melt-chat

A minimal Gradio chat app for talking to a MELT (Fondue) speech-LLM checkpoint
by text, microphone, or uploaded audio, over several turns, with adjustable
generation settings. Exploration tool, not a measurement tool — numbers come
from `melt-eval`.

## Install

The dedicated venv lives on scratch (nothing sizeable under `$HOME`):

```bash
df -h /mnt/scratch-artemis   # expect well over 50 GB free
export UV_CACHE_DIR=${UV_CACHE_DIR:-/mnt/scratch-artemis/giuseppe/.cache/uv}
uv venv --python 3.12.9 /mnt/scratch-artemis/giuseppe/venvs/melt-chat
```

### Relocate the venv's base Python onto scratch (do this on nyx)

`uv venv` above points the venv at uv's managed Python under
`~/.local/share/uv/python/...` — a nyx-local `$HOME` path that does not exist
on artemis, which would leave the shared venv unusable there. Copy that Python
onto the shared scratch tree and repoint the venv at it (the same venv then
runs on both machines):

```bash
mkdir -p /mnt/scratch-artemis/giuseppe/venvs/uv-python
cp -a ~/.local/share/uv/python/cpython-3.12.9-linux-x86_64-gnu \
      /mnt/scratch-artemis/giuseppe/venvs/uv-python/
ln -sf /mnt/scratch-artemis/giuseppe/venvs/uv-python/cpython-3.12.9-linux-x86_64-gnu/bin/python3.12 \
       /mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/python
# and in /mnt/scratch-artemis/giuseppe/venvs/melt-chat/pyvenv.cfg set:
#   home = /mnt/scratch-artemis/giuseppe/venvs/uv-python/cpython-3.12.9-linux-x86_64-gnu/bin
```

Verify both sides (CPU only, no GPU touched):

```bash
/mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/python --version   # Python 3.12.9
ssh artemis '/mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/python -c "import sys; print(sys.version)"'
```

(For a fresh venv on a machine where the managed Python is not yet on scratch,
copy it first and point `uv venv --python <copied python3.12>` at the copy.)

### Packages: the torch wheel workaround, and flash-attn

The installed set (verified 2026-12-17, after adding `pyarrow`): torch
2.9.1+cu126, transformers 5.16.1, flash-attn 2.8.3, gradio 6.33.1, einops
0.8.2, soundfile, soxr, numpy, PyYAML, pyarrow; `melt-chat` itself installed
editable (`.[melt,dev]`).

An existing venv that predates `pyarrow` is updated with:

```bash
VIRTUAL_ENV=/mnt/scratch-artemis/giuseppe/venvs/melt-chat UV_CACHE_DIR=/mnt/scratch-artemis/giuseppe/.cache/uv uv pip install pyarrow
```

Known-good install, in order. First create the venv and relocate its base
Python onto scratch as shown above (`uv venv --python 3.12.9
/mnt/scratch-artemis/giuseppe/venvs/melt-chat`, then the relocation steps),
then run this block from the repo root:

```bash
export UV_CACHE_DIR=${UV_CACHE_DIR:-/mnt/scratch-artemis/giuseppe/.cache/uv}
export VIRTUAL_ENV=/mnt/scratch-artemis/giuseppe/venvs/melt-chat
mkdir -p /mnt/scratch-artemis/giuseppe/wheelhouse
curl -fL -o /mnt/scratch-artemis/giuseppe/wheelhouse/torch-2.9.1+cu126-cp312-cp312-manylinux_2_28_x86_64.whl \
  https://download.pytorch.org/whl/cu126/torch-2.9.1%2Bcu126-cp312-cp312-manylinux_2_28_x86_64.whl
uv pip install /mnt/scratch-artemis/giuseppe/wheelhouse/torch-2.9.1+cu126-cp312-cp312-manylinux_2_28_x86_64.whl
curl -fL -o /mnt/scratch-artemis/giuseppe/wheelhouse/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl \
  https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
uv pip install /mnt/scratch-artemis/giuseppe/wheelhouse/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl einops
uv pip install -e '.[melt,dev]'
```

Why the torch and flash-attn wheels are fetched with `curl` first:

- uv could not fetch `torch` metadata from `download-r2.pytorch.org` (blocked
  by the proxy: "tunnel error: unsuccessful"), although
  `download.pytorch.org` itself was reachable with `curl`. So torch
  (2.9.1+cu126, as pinned in `pyproject.toml`) is installed first from the
  local wheel in `/mnt/scratch-artemis/giuseppe/wheelhouse/`. With torch
  already installed, the final `uv pip install -e '.[melt,dev]'` from the repo
  root does not need to fetch torch from the broken PyTorch index; its
  remaining dependencies come from PyPI.
- flash-attn 2.8.3 is installed from the prebuilt wheel
  `flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`
  from the Dao-AILab/flash-attention v2.8.3 GitHub release (the same wheel
  the melteval venv uses; also kept in the wheelhouse above). Never compile
  flash-attn on a GPU node. `einops` is flash-attn's dependency, so it is
  installed from PyPI in the same `uv pip install` command as the flash-attn
  wheel. Because flash-attn is installed, profiles do not need
  `attn_implementation: sdpa`.

`melt` itself is not installed into this venv; it comes from the
training-main checkout on `PYTHONPATH` (as in
`/mnt/scratch-artemis/giuseppe/melt-data/pyextras/melt-main/activate`). No
extra packages beyond torch/transformers/flash-attn were needed to import it
into this venv:

```bash
export PYTHONPATH=/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main
PYTHONPATH=/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main \
  /mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/python \
  -c "from melt.modeling import MELTForCausalLM, MELTProcessor; print('ok')"   # -> ok
```

One sharing caveat: the venv is shared between nyx and artemis, but the two
checkouts live at different paths, and the venv's editable install points at
the nyx path. That is fine — jobs find `meltchat` from the checkout they were
submitted from, because `infra/sites/artemis.sh` puts training-main first and
this repo's root on `PYTHONPATH`, and `serve.sbatch`/`smoke.sbatch` run from
the repo root. Do not "fix" it by reinstalling editable on artemis; that would
just break nyx instead.

Uploaded `.webm`/`.m4a` clips decode through an `ffmpeg` binary when one is on
`PATH` (artemis has a spack ffmpeg 6.1.1 that is not on `PATH` by default;
`infra/sites/artemis.sh` prepends its `bin/` dir when present). Without
ffmpeg such uploads are rejected with a visible message naming the file —
audio is never silently dropped. Microphone recordings arrive as PCM WAV from
Gradio and decode without ffmpeg.

## Profiles and text-only use

A profile YAML under `configs/models/` names a checkpoint worth keeping a
name for. Two Fondue profiles are kept:

- `configs/models/fondue-55167.yaml` — the original Fondue checkpoint.
- `configs/models/fondue-anneal-synth-67000.yaml` — the annealed checkpoint
  (`fondue-anneal-keep/checkpoint-67000`).

Run either by pointing `--config` at it, e.g.:

```bash
python -m meltchat --config configs/models/fondue-anneal-synth-67000.yaml
```

(as with any profile, add `--host 0.0.0.0` inside a SLURM job — see below.)

Text-only use needs no special mode: just type a message with no attached
audio and send it. The same ChatML prompt is rendered, with no `<|audio|>`
token, and no audio features are passed to the model. The full model is still
loaded — there is no lightweight text-only path — and Fondue free-form chat
is out of distribution for these checkpoints: they were trained for
transcription/translation, so expect that task behaviour rather than a
general chatbot.

## Run inside an allocation

GPU work goes through SLURM, never a bare command on a login shell. A typical
interactive allocation request on artemis is:

```bash
salloc --partition=a6000 --qos=gpu-short --gpus=1 --time=04:00:00
# now on the allocated node:
cd ~/melt-proj/melt-chat
source infra/sites/artemis.sh && source "$VENV_PATH"
python -m meltchat --config configs/models/fondue-55167.yaml --host 0.0.0.0
```

`--host 0.0.0.0` is needed inside the job so the tunnel (below) can reach the
app; outside SLURM the default bind is `127.0.0.1`. The server prints a ready
message with the exact tunnel command. For UI-only work without a GPU, the
fake backend needs no model and runs anywhere (CPU):

```bash
source infra/sites/artemis.sh && source "$VENV_PATH"
python -m meltchat --backend echo
```

## Run as a job

```bash
# on artemis, from the repo root
cd ~/melt-proj/melt-chat && git pull
infra/submit.sh artemis configs/models/fondue-55167.yaml
```

`infra/submit.sh <site> <profile.yaml> [-- <extra app args...>]` submits
`infra/serve.sbatch`, which sources the site file, activates the venv, `cd`s
to the repo root and runs `python -m meltchat --config <profile> --host
0.0.0.0`. It creates the log directory on scratch
(`/mnt/scratch-artemis/giuseppe/melt-chat/logs`), names the job
`meltchat-<profile stem>`, writes to `$LOG_DIR/%x-%j.log`, and after submitting
prints the job id and the `tail -f` command for the log. Add `--dry-run` to
print the exact `sbatch` command instead of running it, pass extra app args
after `--` (e.g. `-- --port 7861`), and override the scheduler defaults with
`MELT_TIME` / `MELT_PARTITION` / `MELT_QOS` (see `infra/sites/artemis.sh`).

Smoke test (loads the backend on a GPU and runs ASR → follow-up → seeded
sampling checks; prints every reply and timing). Without `--audio` it uses
the first entry of the LibriSpeech validation frozen set
(`2277-149896-0000.flac`, 6.59 s, extracted from that set's Shar locator
under `/mnt/scratch-nyx/giuseppe/melt/melt-data/shar/librispeech/clean/validation`;
see `infra/smoke.py`):

```bash
sbatch infra/smoke.sbatch configs/models/fondue-55167.yaml
# optional: sbatch infra/smoke.sbatch configs/models/fondue-55167.yaml --audio /path/to/clip.wav
```

Logs land in the same scratch log dir (`meltchat-smoke-%j.log`); create it once
with `mkdir -p /mnt/scratch-artemis/giuseppe/melt-chat/logs` if absent
(`submit.sh` creates it; the smoke job's log is opened by SLURM before the
script runs, so the directory must already exist).

## Local Shar segments

The chat UI has a right-hand "Local audio segments" side panel for sampling
real clips from the local Shar tree. It contains:

- a **Dataset** dropdown starting at `Any dataset` plus every discovered
  dataset (only datasets with usable leaves appear). Currently 10 of the 11
  families with mirrored ASR parquet appear; `instructs2s200k` is excluded
  because its cuts shards are gz-only, with no indexed plain Shar leaf;
- a **Load random segment** button;
- an audio player previewing the loaded clip;
- a metadata block showing dataset, language, split, duration, cut id, the
  ASR model, its WER/CER, and the reference transcript.

Loading a segment attaches its WAV to the message box as an unsent file: any
text you already typed is preserved, and an earlier unsent attachment is
replaced rather than accumulated. A typical multi-turn session:

1. Load a clip, type "Transcribe this into English", send.
2. Load a second clip, type "Now translate this other one into Italian", send.

The first turn's clip stays in the conversation history and is re-sent on the
second turn, in order, alongside the new one.

Sampling only considers rows that are `asr_status == "scored"`, have a
non-null WER or CER, a non-empty reference transcript, and a duration within
the model's per-clip limit (`max_audio_seconds`, read from the feature
extractor). Only indexed, uncompressed Shar leaves are used — the three
gz-only leaves have no `.idx` sidecar and are excluded. The cut id in the
stats/ASR parquet rows is verified against the Shar cut manifest before the
recording is extracted; on any mismatch or decode failure a visible error is
shown instead of a reply.

Roots (all on scratch, none under `$HOME`):

- Shar leaves: `/mnt/scratch-nyx/giuseppe/melt/melt-data/shar`
  (override with `MELTCHAT_SHAR_ROOT`)
- Stats parquet: `/mnt/scratch-nyx/giuseppe/melt/melt-data/shar-stats`
  (override with `MELTCHAT_SHAR_STATS_ROOT`)
- ASR/WER parquet: `/mnt/scratch-nyx/giuseppe/melt/melt-data/shar-asr-wer`
  (override with `MELTCHAT_SHAR_ASR_ROOT`)

Extracted WAVs are written to a `meltchat-segments/` directory inside
`$GRADIO_TEMP_DIR` (set it to a scratch path; nothing is written under
`$HOME`). No `lhotse` or `melteval` is used — the Shar reader consumes the
`.idx` offsets directly and the stats/ASR parquet files are read one small
row group at a time. The app works without any of the data roots: with the
echo backend, or when no datasets are discovered, the side panel shows a
hint ("No local segment data is available.") and loading a segment reports a
visible error rather than breaking the chat.

## Tunnel, and sharing with colleagues

There is deliberately no `--share` flag and no public link: the app is exposed
only through an SSH tunnel (compute nodes have no outbound internet anyway).
When the app starts inside SLURM it prints the ready message, e.g.:

```
meltchat ready on <node>:7860
from your laptop:  ssh -N -L 7860:<node>:7860 artemis
then open:         http://localhost:7860
```

Run that `ssh -N -L` command on your own machine, then open
`http://localhost:7860`. To share a running instance with colleagues, each of
them runs the same tunnel command from their own machine (they need ssh access
to artemis as themselves) and opens their own `http://localhost:7860` — every
colleague gets the same app on the same node:port, through their own tunnel.
No public share links are created at any point. If you want a shared session
to require a login, launch with `--auth user:password` (pass it through
`submit.sh` after `--`).

## Microphone caveat

Browsers only grant microphone access on `https://` pages or on
`http://localhost`. Opening `http://<compute-node>:<port>` directly therefore
loses the microphone (and shows a permissions error or a dead mic button).
Over the SSH tunnel the app *is* `http://localhost:<port>`, so the mic works —
always use the tunnel URL, never the node address directly.

Audio rules in the app: 16 kHz mono float32; at most 30 s per clip (read from
the model's feature extractor, never hard-coded, never truncated — longer
clips are rejected with a visible message). WAV/FLAC/OGG/MP3 decode directly;
`.webm`/`.m4a` uploads decode via ffmpeg when present (see Install), else are
rejected visibly naming the file. Mic recordings arrive as PCM WAV from
Gradio, so they never need ffmpeg.

## Adding a backend

New model families are added as one module under `meltchat/backends/`, with no
change to the UI (`meltchat/app.py` must not mention any family by name — if
adding a family seems to require editing it, the seam is in the wrong place):

1. Create `meltchat/backends/<family>.py` with a `Backend` subclass. It owns
   all prompt rendering for its family, sets `sampling_rate` and
   `max_audio_seconds` from the model's processor/feature extractor (never
   hard-coded), and yields cumulative reply text from `generate()`.
2. Register it with one line in the `BACKENDS` dict in
   `meltchat/backends/__init__.py` (`name -> "meltchat.backends.<family>:<Class>"`).
   Heavy imports (torch/transformers/the family stack) stay inside the module's
   `__init__`/`generate`, so importing the registry stays cheap — the MELT
   backend (`meltchat/backends/melt.py`) is the worked example.
3. Add a profile YAML under `configs/models/` naming the backend, the
   checkpoint, and any family-specific config. A checkpoint must be prompted
   in the format it was trained in — for MELT that means `format_config` is
   required with no default; never guess a format silently.
4. Install any new dependencies into the venv on scratch with `uv` (see
   Install; nothing sizeable under `$HOME`), and smoke-test it (see above).

## Tests

```bash
PYTHONPATH=/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main \
  /mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/python -m pytest -q
/mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/ruff check .
```

`PYTHONPATH` above is only so the MELT-backend tests can import `melt` on CPU;
the infra tests (`tests/test_infra.py`) cover `bash -n` on every script, the
`submit.sh --dry-run` command, the site file's scratch paths, and the smoke
script against the echo backend. The MELT-backend suite also includes real
Fondue tokenizer tests (they run, not skip, when the processor directory is
present) that check text-only turns render as plain ChatML with no
`<|audio|>` token and that `generate()` passes no audio features.

Loading an actual checkpoint on CPU is opt-in and runs only with
`MELTCHAT_CPU_MODEL=1`:

```bash
MELTCHAT_CPU_MODEL=1 PYTHONPATH=/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main \
  /mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/python \
  -m pytest tests/test_melt_backend.py -q -k "cpu_integration_generate"
```

That covers both the audio and text-only CPU integration tests (CPU only,
never a GPU). GPU checks still run only via SLURM on artemis — never directly.

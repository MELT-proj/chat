# melt-chat — design

Date: 2026-12-16
Status: approved 2026-12-16

A minimal web chat for talking to a MELT speech-LLM checkpoint (first: Fondue) by
text and by voice, with the generation parameters exposed. Built on Gradio's
`ChatInterface`. Its own repository, sibling of `melt-eval`.

---

## 1. Intent

Giuseppe wants to *play with* a checkpoint: record a sentence, ask for a
transcript or a translation, follow up, change the sampling settings, try again.
It is an exploration tool, not a measurement tool — numbers come from
`melt-eval`.

How it is used:

- **Mostly by Giuseppe himself**, inside GPU time already obtained through SLURM
  on artemis (an `sbatch` job, or an interactive allocation). The app loads one
  model when it starts and lives as long as the job.
- **Occasionally shared with a colleague** for the duration of that job.

Later it must also serve **SMURF** checkpoints (NeMo/SALM), and possibly other
models. The app has to be shaped so that adding a family is one new module, with
no change to the UI.

## 2. Goals, non-goals, anti-goals

**Goals**

1. Chat with a Fondue checkpoint in a browser: type a message, record from the
   microphone, upload an audio file, or combine text and audio in one message.
2. Multi-turn: every turn (text and audio of earlier turns included) is sent
   back to the model on each new message.
3. Generation parameters adjustable from the UI, per message.
4. A model-family seam: a small backend interface plus a registry. MELT now,
   SMURF next.
5. Easy to start inside a SLURM allocation and easy to reach from a laptop.
6. Minimal: a few hundred lines of application code, few dependencies.

**Non-goals**

- Loading several models in one process, or switching checkpoints from the UI.
  One process serves one model. Restart the app to change model. *(A checkpoint
  dropdown can come later; nothing here should prevent it.)*
- Saving conversations, accounts, a database, analytics.
- Scoring, evaluation, comparison against references.
- Running without a GPU as a supported mode. (CPU is allowed to work, it is not
  designed for.)
- A Flask/HTML/JS front end. Gradio was chosen (§4).

**Anti-goals** — it "works" but is a failure if:

- **A checkpoint is prompted in a format it was not trained in, silently.** Same
  rule as `melt-eval` (see its AGENTS.md, "Prompt/format parity"): a MELT
  checkpoint's chat-template use and audio token come from the run's
  `training_config.yaml` or an explicit format config, never from a default.
  A wrong format still produces fluent text, which is exactly why it is dangerous.
- **Audio is silently dropped or truncated.** A recording that is too long, or a
  file that cannot be decoded, produces a visible message in the UI, not a reply
  generated from part of the input or from text alone.
- **The UI module knows about a model family.** If adding SMURF requires editing
  `app.py`, the seam is in the wrong place.
- **The model is exposed outside the cluster.** Access is through an SSH
  tunnel only.
- **Anything sizeable is written under `$HOME`** on artemis (GlusterFS-synced,
  quota'd): recordings, Gradio's cache, venvs and logs live on scratch.

## 3. Constraints and facts the design rests on

- **No GPU on nyx** (where this was designed); GPUs are on artemis and are used
  **only through SLURM** — never a bare process on the workstation, not even for
  a smoke test. This rule from `melt-eval/AGENTS.md` is copied into the new
  repo's AGENTS.md. CPU-only work (unit tests, lint) runs directly.
- **Fondue** = Whisper-large-v3 encoder + MoE audio adapter + EuroLLM-1.7B-Instruct
  decoder; ~9 GB per checkpoint in bf16.
  - Checkpoints: `/mnt/scratch-nyx/giuseppe/fondue-keep/checkpoint-<step>/`
    (HF-format `MELTForCausalLM`; no processor, no training config beside them).
  - Processor (tokenizer + chat template + Whisper feature extractor):
    `/mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/processor`
  - Format: `/mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/eval_format.yaml`
    (`apply_chat_template: true`, `chat_template_config: chatml`,
    `audio_token: <|audio|>`), consistent with that folder's `training_config.yaml`.
  - The chat template (`processor/chat_template.jinja`) is plain ChatML that loops
    over all messages and supports `add_generation_prompt`. Multi-turn renders
    without special handling.
  - `MELTProcessor` accepts several audio clips per prompt
    (`audio=[[clip1, clip2, ...]]`, one `<|audio|>` per clip, in order).
  - The feature extractor is 16 kHz mono, **30 s per clip** (`n_samples: 480000`).
  - The MoE adapter needs the **`main` training checkout**; the installed `melt`
    in the melteval venv is too old (see the `venv:` shim in
    `melt-eval/configs/eval/speechval-fondue.yaml`, which puts
    `/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main` on `PYTHONPATH`).
  - `from_pretrained` defaults to `flash_attention_2` in melt-eval; it must be
    overridable (`sdpa`/`eager`) for a box without flash-attn.
- **Fondue was trained only on single-turn ASR and speech translation**, with
  fixed prompts (`"Transcribe the following {lang} audio: {audio_token}"`,
  `"Translate the following audio into {lang}: {audio_token}"`). Free chat and
  follow-up turns are out of distribution. The app supports them anyway; it
  makes the in-distribution prompts one click away (§5.4) and says plainly in
  the header that multi-turn is outside what the model was trained on.
- **SMURF** (for later): NeMo `SALM` subclass, Lightning `.ckpt`. Its
  `generate()` applies its *own* chat template and expands its own
  `<|audioplaceholder|>` (`model.audio_locator_tag`) inside generation; it takes
  `prompts=[[{"role","content"}, ...]]`, `audios` (B,T) float32 and `audio_lens`.
  Its stack **does not co-install** with MELT's — a SMURF backend runs from a
  different venv. Reference implementation:
  `melt-eval/melteval/providers/smurf.py`, `melt-eval/docs/smurf-provider.md`.
- **Browsers only grant microphone access on secure origins**: `https://…` or
  `http://localhost`. Over an SSH tunnel the app *is* `localhost`, so the mic
  works. `http://<node>:<port>` opened directly will show the chat but the mic
  button will fail. This shapes §5.7.
- Conventions inherited from MELT-proj: `uv`, `ruff` (line length 119), type
  hints on signatures, docstrings on public functions, **no `typing` imports**
  (builtins and `collections.abc` only), tests in `tests/`.

## 4. Approaches considered

| | Approach | Trade-off | |
|---|---|---|---|
| **A** | **Gradio `ChatInterface`, `multimodal=True`**, settings as `additional_inputs` | Mic, upload, history, streaming, clear/retry/undo come for free; ~150 lines of UI. Layout is Gradio's; little control over how audio looks in history. | **Chosen** |
| B | Gradio `Blocks`, hand-assembled (Chatbot + Audio + Textbox + sliders) | Full control (checkpoint picker, preset buttons, regenerate-with-new-settings), ~2× the code. | Natural evolution path if A gets tight. |
| C | Flask + plain HTML/JS (`MediaRecorder`, own history) | No Gradio dependency, full control; several times the code, re-implements what Gradio gives. | Rejected: only a fallback if Gradio were too complex, and it is not. |

Giuseppe picked **A**. Training-prompt presets (a B-style feature) are done
through `ChatInterface`'s `examples`, so A is enough.

## 5. Design

### 5.1 Repository

- Local path: `/home/giuseppe/melt-proj/melt-chat` (sibling of `melt-eval`,
  `training`). On artemis it is cloned the same way, under `$HOME` (source only).
- GitHub: **`MELT-proj/chat`** (approved), **private** *(my call — `MELT-proj/eval` is
  public; flipping visibility later is one setting)*. The first plan task creates it.
- Python package: `meltchat`. Python ≥ 3.10. Managed with `uv`.

```
melt-chat/
  AGENTS.md              # conventions + the artemis rules (GPU via SLURM only, nothing big in $HOME)
  README.md              # install, run interactively, run via sbatch, tunnel, sharing
  pyproject.toml         # core deps; extras: [melt], [dev]
  meltchat/
    __init__.py
    __main__.py          # CLI: python -m meltchat --config ... (thin)
    conversation.py      # Turn, GenerationParams, Preset — family-neutral data types
    audio.py             # load/resample/validate audio files -> float32 mono arrays
    history.py           # Gradio history + new message -> list[Turn]
    app.py               # builds the gr.ChatInterface; knows only the Backend interface
    config.py            # load a model profile YAML, merge CLI overrides
    backends/
      __init__.py        # registry: name -> "module:Class", lazy import
      base.py            # Backend abstract class
      echo.py            # fake backend for UI dev and tests (no torch)
      melt.py            # MELT checkpoints (Fondue)
      # smurf.py         # later
  configs/
    models/
      fondue-55167.yaml  # one profile per checkpoint worth keeping a name for
  infra/
    sites/artemis.sh     # venv path, scratch paths, HF offline, SBATCH_ARGS
    serve.sbatch         # starts the app on a GPU node, prints the tunnel command
    submit.sh            # submit.sh <site> <profile.yaml> [-- extra app args]
  tests/
```

### 5.2 The seam: family-neutral types and the `Backend` interface

`meltchat/conversation.py` (no torch, no gradio):

```python
@dataclass
class Turn:
    role: str                      # "system" | "user" | "assistant"
    text: str                      # may be ""
    audio: list[np.ndarray]        # float32 mono at the backend's sampling_rate; [] if none

@dataclass
class GenerationParams:
    max_new_tokens: int = 256
    do_sample: bool = False        # greedy by default, as in melt-eval
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0
    num_beams: int = 1
    seed: int | None = None        # set before each generation when given

@dataclass
class Preset:
    label: str                     # shown on the example button
    text: str                      # placed in the message box
```

**Audio placement rule (family-neutral):** a turn's audio clips come *after* its
text, in order. This matches every training template of Fondue
(`"... : {audio_token}"`) and the way SMURF is prompted in melt-eval. Each
backend turns that into its own token(s). Arbitrary placement (audio mid-text)
is a non-goal for now.

`meltchat/backends/base.py`:

```python
class Backend(abc.ABC):
    name: str                       # e.g. "melt"
    sampling_rate: int              # what audio must be resampled to
    max_audio_seconds: float | None # per clip; None = no limit

    @abc.abstractmethod
    def __init__(self, profile: dict) -> None: ...   # loads the model

    @abc.abstractmethod
    def generate(self, turns: list[Turn], params: GenerationParams) -> Iterator[str]:
        """Yield the reply so far (cumulative text). One yield is fine for a
        backend that cannot stream."""

    def presets(self) -> list[Preset]: return []
    def describe(self) -> str: ...  # one line for the UI header: family, checkpoint, device, dtype
```

Rules every backend follows:

- It owns **all** prompt rendering for its family (chat template, audio token,
  system-prompt placement). The app never builds a prompt string.
- It raises `BackendInputError(message)` for input it cannot honour (too long,
  no format for multi-turn, ...). The app shows it with `gr.Error`/`gr.Warning`.
  It never quietly drops a turn or a clip.
- It only imports torch/its model stack inside `__init__`/methods, so the
  registry and the UI import without a GPU stack.

**Registry** (`backends/__init__.py`): `BACKENDS = {"melt": "meltchat.backends.melt:MELTBackend", "echo": "meltchat.backends.echo:EchoBackend"}`
and `load_backend(name, profile) -> Backend` that imports lazily. Adding SMURF
= add `smurf.py` + one registry line + a profile YAML + (on the cluster) a venv.

### 5.3 From Gradio history to turns (`history.py`)

`gr.ChatInterface(multimodal=True, type="messages")` calls
`fn(message, history, *additional_inputs)` with `message = {"text": str, "files": [paths]}`
and `history` in the OpenAI-style messages format, **where a user message's
files are stored as separate history entries** from its text. `history.py`:

- merges consecutive user entries back into one `Turn` (text + all its audio),
- turns assistant entries into `Turn(role="assistant", text=...)`,
- prepends `Turn(role="system", ...)` when the system-prompt field is non-empty,
- decodes each audio file through `audio.py` (mono, resample to
  `backend.sampling_rate`, check `backend.max_audio_seconds`),
- rejects non-audio uploads with a visible message.

This is the one place that knows Gradio's history shape. It is pure and unit
tested against recorded examples of real Gradio history (the builder captures
those from the installed Gradio version; the shape has changed across Gradio
majors).

Decoded audio is re-read from disk every turn (simple, and a 30 s clip is
cheap); caching is not needed.

### 5.4 The UI (`app.py`)

One `gr.ChatInterface`:

- `multimodal=True`; textbox is a `gr.MultimodalTextbox` with
  `sources=["microphone", "upload"]`, `file_types=["audio"]`.
- `type="messages"`, streaming (the `fn` is a generator yielding cumulative text).
- **Header** (`description`): `backend.describe()` plus one line for Fondue:
  "trained on single-turn ASR/ST only — free chat and follow-ups are out of distribution."
- **`additional_inputs`** in an accordion "Generation settings", open by default:
  system prompt (textbox, empty; generic label — the Fondue note lives in the backend's header notice),
  do_sample (checkbox), temperature, top_p, top_k, max_new_tokens,
  repetition_penalty, num_beams (sliders), seed (number, blank = random).
  Defaults from `GenerationParams`, overridable per profile.
- **Presets** = `examples` from `backend.presets()`, configured to *fill* the
  message box rather than submit, so the user then records/attaches audio.
  Fondue presets: the two training templates instantiated for a handful of
  languages (English, Italian, German, French, Spanish ASR; translate into
  English/Italian/German). The `{audio_token}` part of the template is dropped
  because audio placement handles it.
- Built-ins kept: clear, retry, undo.
- `num_beams > 1`: no streaming (yield once). Sampling settings are ignored by
  the model when `do_sample` is off; the UI may grey them out but need not.
- Concurrency: one generation at a time (Gradio's default queue concurrency of
  1 per event). A second user waits in the queue — fine for a shared demo.

Sketch:

```
┌ MELT chat — melt · fondue checkpoint-55167 · cuda:0 · bf16 ──────────────┐
│ Trained on single-turn ASR/ST only; free chat is out of distribution.    │
│                                                                          │
│  [user]  Transcribe the following English audio:  ▶ 0:07 recording.wav  │
│  [bot]   the meeting has been moved to thursday afternoon                │
│  [user]  Now translate it into Italian.                                  │
│  [bot]   La riunione è stata spostata a giovedì pomeriggio ▍             │
│                                                                          │
│ [ 🎤  📎  Type a message…                                        ➤ ]     │
│ Examples: [Transcribe EN] [Transcribe IT] [Translate → Italian] …        │
│ ▾ Generation settings                                                    │
│   System prompt [                    ]   do_sample [ ]  seed [    ]      │
│   temperature ──●── 0.7   top_p ──●── 0.9   top_k ──●── 50              │
│   max_new_tokens ──●── 256   repetition_penalty ●── 1.0   beams ●── 1   │
└──────────────────────────────────────────────────────────────────────────┘
```

### 5.5 The MELT backend (`backends/melt.py`)

Profile keys: `checkpoint`, `processor` (default: the checkpoint dir),
`format_config` (path to a `training_config.yaml` or an `eval_format.yaml`;
**required** — no default, per the parity rule), `device` (default `cuda` if
available), `dtype` (default `bfloat16`), `attn_implementation`
(default `flash_attention_2`), optional `presets` and `defaults` (generation
defaults).

- Load: `MELTForCausalLM.from_pretrained(checkpoint, dtype=..., attn_implementation=...)`,
  `.to(device).eval()`; `MELTProcessor.from_pretrained(processor)`. Same calls as
  `melt-eval/melteval/providers/melt.py`.
- Format: read `apply_chat_template` and `audio_token` (under
  `data:`/`model.decoder:` as in the Fondue files). The keys and their
  locations are those `melt-eval/melteval/prompt.py::load_format_spec` reads.
  Mirror that small reader. **Do not import `melteval`**: it pulls in
  `inspect_ai`, and the app must not depend on the eval harness.
- Render: for each turn, content = `text` + (`" "` if both) + `" ".join([audio_token] * len(audio))`;
  then `processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`.
  If the format says `apply_chat_template: false`, there is no trained way to
  express several turns: render only the last user turn as raw text and show a
  warning that history is not sent. *(My call. Not reachable with Fondue.)*
- Inputs: `processor(text=[prompt], audio=[all_clips_in_order] or None, sampling_rate=16000, return_tensors="pt")`;
  move to device; cast `input_features` to the model dtype (the processor emits
  float32; bf16 model fails in the encoder otherwise — see the comment in
  melt-eval's provider); pass `attention_mask` and `features_attention_mask`.
- Generate: `model.generate(..., **params)` with a `TextIteratorStreamer`
  (`skip_prompt=True`, `skip_special_tokens=True`) in a background thread; yield
  the accumulated text. Map `GenerationParams` to HF kwargs (omit sampling keys
  when `do_sample` is false). `torch.manual_seed(seed)` when a seed is given.
  `MELTForCausalLM.generate` passes `**kwargs` (including `streamer`) through to
  the decoder's `generate` (verified: `training/melt/modeling/modeling_melt.py`,
  ~l. 2106–2112), so streaming works. Under `inputs_embeds` only new tokens come out.
  Either way the output must be only the reply.
- Limits: `sampling_rate = 16000`, `max_audio_seconds = 30.0` (from the feature
  extractor's `n_samples / sampling_rate`, read at load, not hard-coded). A
  longer clip → `BackendInputError("clip is 41 s; this model takes at most 30 s per clip")`.
  If the rendered input exceeds the decoder's context, also `BackendInputError`
  with a "clear the conversation" hint. The builder determines how to count
  merged audio+text length (or catches the failure and converts it).
- `describe()`: `melt · <checkpoint dir name> · <device> · <dtype>`.

Profile example (`configs/models/fondue-55167.yaml`):

```yaml
backend: melt
checkpoint: /mnt/scratch-nyx/giuseppe/fondue-keep/checkpoint-55167
processor: /mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/processor
format_config: /mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/eval_format.yaml
dtype: bfloat16
attn_implementation: flash_attention_2
```

### 5.6 The echo backend

`backends/echo.py`: no torch. Replies with a summary of what it received
(roles, text, number and duration of clips, the params). Used by the tests and
to work on the UI on a machine without a GPU, e.g. `python -m meltchat --backend echo`.

### 5.7 Running it

**CLI** (`python -m meltchat`): `--config <profile.yaml>` or `--backend <name>`,
plus overrides `--checkpoint`, `--device`, `--dtype`, `--attn-implementation`;
server options `--host` (default `127.0.0.1`), `--port` (default: first free from 7860),
`--auth user:password` (optional). No `--share` flag (see Sharing below).
Prints the URL and, when it detects a SLURM job (`SLURM_JOB_ID`), the tunnel
command for the node it is on.

**Two ways to start on artemis:**

1. *Inside an allocation Giuseppe already holds* (`salloc`/`srun --pty`):
   `source infra/sites/artemis.sh && python -m meltchat --config configs/models/fondue-55167.yaml --host 0.0.0.0`.
2. *As a batch job*: `infra/submit.sh artemis configs/models/fondue-55167.yaml [-- <extra app args>]`
   → `sbatch infra/serve.sbatch` with the site's `SBATCH_ARGS` (default 4 h,
   1 GPU, `a6000`/`gpu-short`, overridable by `MELT_TIME`, `MELT_PARTITION`,
   `MELT_QOS` exactly as in melt-eval). The job log shows, once the model is
   loaded:
   ```
   meltchat ready on gpu-node-07:7861
   from your laptop:  ssh -N -L 7860:gpu-node-07:7861 artemis
   then open:         http://localhost:7860
   ```

`infra/sites/artemis.sh` sets: the venv (§5.8), `PYTHONPATH` for the
training-main checkout, `HF_HOME` on scratch, `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`,
`GRADIO_TEMP_DIR` on scratch (recordings land there), `XDG_DATA_HOME` on scratch,
`SBATCH_ARGS`. Logs go to `/mnt/scratch-artemis/giuseppe/melt-chat/logs`.

**Sharing** (settled with Giuseppe: colleagues have artemis accounts; artemis
GPU nodes have **no outbound internet**):
- A colleague runs the same `ssh -N -L <local>:<node>:<port> artemis` printed in
  the job log and opens `http://localhost:<local>`. Mic works (localhost is a
  secure origin). Nothing leaves the cluster.
- Gradio's public `share=True` link is **not offered**: it needs internet from
  the compute node, which artemis does not have. Not adding the flag keeps the
  app minimal and keeps an unreleased checkpoint off the public internet.
- The README states that opening `http://<node>:<port>` directly loses the mic.

Gradio's temp files are deleted on shutdown (`delete_cache`), and nothing is
saved beyond the job.

### 5.8 Environments

- **MELT venv** on artemis: `/mnt/scratch-artemis/giuseppe/venvs/melt-chat`,
  built with `uv`: torch (CUDA build matching the melteval venv), `flash-attn`
  if the melteval venv has one that can be reused, `melt-proj` from the
  training-main checkout (editable, or via the `PYTHONPATH` shim as melt-eval
  does), plus `meltchat[melt]`. *(My call: a dedicated venv rather than adding
  gradio to the melteval venv — keeps the eval environment untouched.)* The
  builder may instead layer gradio over the existing melteval venv with the
  existing shim `/mnt/scratch-artemis/giuseppe/melt-data/pyextras/melt-main/activate` if building torch+flash-attn again is costly. Either
  way the result is documented in README and `infra/sites/artemis.sh`.
- `pyproject.toml`: core deps = `gradio` (pin the current major), `numpy`,
  `soundfile`, `soxr` (resampling; no torch), `pyyaml`. Extra `melt` = `torch`,
  `transformers` (as required by melt-proj). Extra `dev` = `pytest`, `ruff`.
- **SMURF later**: its own venv (the stacks do not co-install), its own site
  variable (`VENV_PATH` per profile, chosen by `submit.sh` from the profile's
  `backend`).

### 5.9 Testing

CPU-only, no model weights, run directly:

- `history.py`: Gradio history fixtures (text-only, audio-only, text+audio,
  several clips, multi-turn, system prompt) → expected `Turn` lists.
- `audio.py`: stereo→mono, 44.1/48 kHz→16 kHz, over-length rejection, bad file.
- `GenerationParams` → HF kwargs mapping (sampling keys omitted when greedy).
- Registry: lazy import, unknown backend error.
- MELT rendering **with the real Fondue tokenizer** (processor directory, CPU,
  no model): multi-turn with audio in turns 1 and 3 renders the exact expected
  ChatML string with two `<|audio|>` tokens in the right places and ends with
  `<|im_start|>assistant\n`; single turn equals melt-eval's
  `apply_generation_format` output for the same prompt (parity check). Skips if
  the processor path is absent.
- App smoke: build the `ChatInterface` with the echo backend and call its
  function once (no browser).

GPU smoke (through `sbatch` only, never directly): a script under `infra/`
that loads the Fondue profile and runs one ASR turn on a short bundled-free
audio file from scratch, and one two-turn follow-up, printing both replies.

## 6. Decided vs. left to the builder

**Decided with Giuseppe:** Gradio `ChatInterface` (approach A); separate repo
in the parent directory, pushed to MELT-proj; mic + upload + typed messages;
multi-turn; adjustable generation parameters; modular for SMURF and others;
runs inside a SLURM allocation, mainly personal use, occasionally shared.

**My calls (flagged for review):**
- Package `meltchat`; local dir `melt-chat`. (Repo name `MELT-proj/chat` approved by Giuseppe.)
- Repo visibility **private**; created by the first plan task with `gh repo create MELT-proj/chat --private`.
- One model per process; no checkpoint switching in the UI.
- Greedy decoding by default (matches eval); sampling is one checkbox away.
- Audio always placed after the turn's text.
- Over-30 s clips are rejected, not truncated.
- SSH tunnel is the only sharing path; no `--share` flag.
- MELT backend mirrors melt-eval's loader and format reader instead of importing `melteval`.
- Dedicated `melt-chat` venv on scratch.
- `apply_chat_template: false` checkpoints: last turn only, with a warning.

**Left to the builder:** exact Gradio version and the API details that follow
from it (history shape, how examples fill vs. submit, `delete_cache`); free-port
selection; how to measure merged input length; the exact preset list; whether
to grey out sampling controls; venv construction route (§5.8); log layout.

# melt-chat v2 — random local Shar segments, anneal profile, text-only use

Date: 2026-12-17
Status: draft for approval

This document extends `docs/superpowers/specs/2026-12-16-melt-chat-design.md`
after the v1 app was merged. It keeps every v1 invariant unless stated here.

## 1. Intent

Giuseppe wants to explore checkpoints with the existing web chat while also
pulling real test material from the local Shar corpora:

1. Use any checkpoint as a plain text-only chatbot (no new loader).
2. Add a profile for the latest synth anneal checkpoint, step **67000**.
3. Load a random local Shar segment from the app, see how hard it is
   (Parakeet / Seamless WER/CER) and listen to it in a side panel.
4. Keep loading segments across turns: load one, ask for a transcription,
   load another, ask for a translation of "this other one", etc.

## 2. Feature decisions

### 2.1 Text-only use (no loader change)

The current `MELTBackend` already accepts turns without audio:
`render_prompt` emits no `<|audio|>` tokens, the processor runs with
`audio=None`, and `MELTForCausalLM.generate` skips the audio stack when
`input_features` is absent. We keep loading the full checkpoint (the audio
stack is acceptable) and add no text-decoder-only loading mode.

Work for this feature is limited to:
- tests that lock the text-only path (rendering a text-only conversation
  with the real Fondue tokenizer; generation passing no `input_features`);
- README instructions showing that you can start the app with any profile
  and simply type text (e.g. the 67000 profile).

It remains out of distribution for the Fondue checkpoint (the existing
notice says so), but it works.

### 2.2 Anneal-synth 67000 profile

Add `configs/models/fondue-67000.yaml` (name may be chosen by the builder,
e.g. `fondue-anneal-synth-67000.yaml`):

```yaml
backend: melt
checkpoint: /mnt/scratch-nyx/giuseppe/fondue-anneal-keep/checkpoint-67000
processor: /mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/processor
format_config: /mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/eval_format.yaml
dtype: bfloat16
attn_implementation: flash_attention_2
```

The checkpoint exists and has `.verified`; the processor and eval format are
the same ones used by the existing `fondue-55167` profile. Document the new
profile in README.

### 2.3 Random local Shar segments (side panel)

Chosen UI approach: **keep `gr.ChatInterface`** and add a `gr.Sidebar` to the
same Blocks after construction (verified in Gradio 6.33.1: a sidebar event can
update `ChatInterface`'s `MultimodalTextbox` with a `{"text", "files"}` value
while preserving typed text).

The side panel contains (names/layout are builder details):
- a **dataset** dropdown: `"Any dataset"` (default) plus the local datasets
  that have eligible scored material (the 11 families: `fleurs`, `cv22_sidon`,
  `voxpopuli`, `yodas-granary`, `mls_sidon`, `yodas3`, `librispeech`,
  `peoples_speech`, `falar`, `gigaspeech`, `instructs2s200k`; the displayed
  list is discovered from disk, not hard-coded);
- a **Load random segment** button;
- an **audio player** (`gr.Audio`, file path, read-only) for the loaded clip;
- a **metadata block** showing at least: dataset, language, split, duration,
  cut id, which ASR model scored it, WER and CER, and the **reference
  transcript**.

Sampling rules:
- only rows with `asr_status == "scored"` and at least one of WER/CER present;
- only clips whose `duration_sec` fits `backend.max_audio_seconds` (30 s for
  the MELT backend; `None` means unlimited); the duration is also re-checked
  after decoding;
- only leaves whose Shar directory has indexed uncompressed cut manifests
  (`cuts.*.jsonl` + `.idx`) and matching recording tars (`recording.*.tar` +
  `.idx`); the three gz-only leaves are excluded;
- `"Any dataset"` picks one eligible dataset, then a leaf/row; a specific
  dataset picks only within that dataset. Exact weighting/retry strategy is
  left to the builder, but it must be uniform enough to be useful and must
  fail visibly (never attach a wrong or empty clip);
- on load, decode/resample the segment through the existing audio rules
  (16 kHz mono float32 for MELT), write a WAV under Gradio's temp directory
  (scratch), update the side-panel player and metadata, and attach that WAV
  to the message box **replacing any previous unsent attachment** while
  preserving typed text;
- verification of integrity: the cut id read from the Shar manifest for the
  chosen index must match the stats row's `cut_id`; a mismatch is a visible
  error, not a silent wrong clip;
- no local data / no eligible row / decode failure: visible message (`gr.Error`
  or equivalent), app remains usable;
- files live under `GRADIO_TEMP_DIR` (scratch) and are cleaned up by Gradio's
  cache deletion; nothing sizeable under `$HOME`.

Data access design (chosen): a new module (e.g. `meltchat/segments.py`) using
`pyarrow` for the two parquet trees and a small direct reader for the existing
Shar `.idx` sidecars (little-endian uint64 byte offsets into `cuts.*.jsonl`
and `recording.*.tar`), mirroring the already-verified behaviour of the
training/eval readers. Do **not** add `lhotse` and do **not** import
`melteval`. The existing `load_audio` handles resampling and duration checks.

Data roots default to the current cluster paths:

- `/mnt/scratch-nyx/giuseppe/melt/melt-data/shar`
- `/mnt/scratch-nyx/giuseppe/melt/melt-data/shar-stats`
- `/mnt/scratch-nyx/giuseppe/melt/melt-data/shar-asr-wer`

Allow overriding the three roots via environment variables (builder picks
names, e.g. `MELTCHAT_SHAR_ROOT`, `MELTCHAT_SHAR_STATS_ROOT`,
`MELTCHAT_SHAR_ASR_ROOT`) and/or optional `build_app` arguments so tests and
other machines do not depend on the cluster tree. If the roots are absent the
app still builds and works; the panel reports that no local segments are
available.

`build_app(backend, defaults, segments=...)` keeps existing callers working
(optional keyword argument, default library from environment). Existing tests
must not scan the full cluster tree unnecessarily; inject a synthetic library
or roots in tests.

### 2.4 Multi-turn with loaded segments

No conversation-model change is expected:
- loading attaches the WAV to the next user message; sending it creates a
  normal user turn with text + one audio clip;
- the next load attaches a new clip to the next message; earlier clips remain
  in Gradio history and are re-read on every turn by the existing
  `history_to_turns` / `load_audio` path;
- the MELT backend already sends clips in turn order (turn 1 and turn 3 in the
  prompt, two `<|audio|>` tokens, two arrays to the processor).

Add end-to-end coverage for a two-turn conversation where both user turns
carry loaded/attached random-style clips (and text), plus the existing
backend ordering tests. A user who reloads before sending replaces the unsent
attachment rather than stacking two clips in one message.

## 3. Goals, non-goals, anti-goals

**Goals**
- Random local Shar segment loading from a side panel with dataset filter,
  WER/CER difficulty, reference transcript and audio playback.
- Loaded clips flow through the same composer/history path as uploads and
  microphone recordings, so multi-turn works naturally.
- The 67000 profile loads with one command; text-only use works with the
  existing full-model loader.
- Stay minimal: one small data module, pyarrow only, existing chat machinery.

**Non-goals**
- Loading only the text decoder (explicitly dropped).
- A searchable/browsable dataset UI, saved playlists, or persistent history.
- Editing stats/scores or recomputing WER/CER (read the existing parquet).
- A checkpoint switcher or serve several models in one process.
- Supporting the three gz-only unindexed leaves.

**Anti-goals (failures)**
- A random load silently attaching a clip different from the displayed
  metadata, or attaching audio that fails to decode/overflows.
- A random click writing sizeable files under `$HOME`.
- Importing `melteval`, adding torch/transformers/`melt` to non-backend modules,
  or naming a model family in `app.py`.
- Silently doing nothing or showing only a console error when loading fails.
- Losing earlier-turn clips when a new clip is loaded in a later turn.

## 4. Approach chosen and rejected alternatives

**Chosen: A — `ChatInterface` + `gr.Sidebar` + direct `.idx` reader.**
Sidebar is added inside the existing Blocks; its button event updates the
existing `MultimodalTextbox`, so streaming, history, clear/retry/undo and
existing e2e tests remain intact. Data access uses `pyarrow` plus ~60 lines
of `.idx`/tar random access, avoiding a new lhotse dependency.

Rejected:
- **B — custom `gr.Blocks` chat with a fixed two-column side panel.** Full
  layout control, but reimplements ChatInterface's streaming/history/clear/
  retry/undo and adds regression risk and roughly double the UI code.
- **C — separate dataset-browser page/tab.** More browsing UI than requested;
  breaks the load-and-continue side-panel flow.
- **Adding `lhotse` for Shar reads.** Larger dependency stack for one lookup
  the existing `.idx` sidecars already support directly.

## 5. Constraints

All v1 constraints still apply:
- Python >= 3.10 syntax on 3.12; no `typing` imports; ruff line length 119;
  type hints on signatures and docstrings on public functions/classes; `uv`,
  never pip.
- `meltchat/` outside `meltchat/backends/melt.py` must not import torch,
  transformers or `melt` at module scope; `app.py` names no model family;
  never import `melteval`.
- No GPU use directly; CPU-only tests/lint on nyx; GPU smoke still through
  `sbatch` only.
- Nothing sizeable under `$HOME`; temp audio and caches on scratch.
- Audio rules: 16 kHz mono float32, max from backend feature extractor,
  reject over-long/unreadable audio visibly, never truncate/drop.
- Format parity remains; prompt rendering stays in backends.
- No `--share`; SSH tunnel only; default host `127.0.0.1`; SLURM passes
  `--host 0.0.0.0`.

New dependency: add `pyarrow` to `pyproject.toml` core deps and install it
into the scratch venv with `uv`; update README install notes. (No other new
runtime dependency.)

## 6. Testing (CPU only)

- `segments.py`: synthetic Shar leaf + parquet fixtures in `tmp_path`
  (tiny tar/jsonl/idx + cuts.parquet + asr_wer.parquet, using `pyarrow`),
  covering dataset listing, scored/duration filtering, metadata and WER/CER
  extraction, audio extraction/resampling, cut-id mismatch error, missing
  roots, deterministic sampling injection.
- App: sidebar components and labels, load handler updates player/metadata
  and attaches preserving text, replaces unsent attachment, visible failure
  when no data; existing app tests updated without regressing no-family-name,
  streaming, failed-turn leak, empty refusal, audio errors.
- E2E: two user turns each with an attached clip and text (via
  `gradio_client`, synthetic library or split paths), echo payload shows both
  clips retained in order; text-only message path still works.
- Backend: real Fondue tokenizer text-only rendering (no `<|audio|>`), fake
  model/model call with no audio features; existing real-tokenizer audio tests
  keep running (not skipped).
- Config: new 67000 profile loads and points at the checkpoint.
- Run full pytest + ruff; re-check `grep -rn "from typing\|import typing"`
  empty; update README and AGENTS layout if new module added.

## 7. Left to the builder

- Exact module/function names and API of `segments.py`; RNG/injection shape.
- Exact dataset sampling weights/retry limits and caching of parquet/idx
  metadata; performance on large parquet leaves.
- Exact sidebar labels, markdown formatting, WER/CER percent formatting, env
  var names, and whether the sidebar starts open.
- How `build_app` exposes the segment library for tests and how the CLI
  passes it (if at all).
- Exact synthetic-fixture layout and markdown/copy details.

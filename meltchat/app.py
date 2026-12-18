"""The chat UI: one Gradio ``ChatInterface`` in front of a ``Backend``.

Family-neutral by construction: this module talks only to the ``Backend``
interface (prompt rendering, audio decoding and generation all live in the
backend), so adding a model family never requires editing it. It therefore
never names any family.

Gradio 6.33 notes (checked against the installed package):

- There is no ``type="messages"`` switch any more; the messages history
  format is the only chatbot format. ``history_to_turns`` handles the
  shapes it produces.
- Examples are list-of-lists when ``additional_inputs`` are present;
  ``example_labels`` supplies the button labels and
  ``run_examples_on_click=False`` makes a click fill the message box
  instead of submitting (``cache_examples=False`` keeps it that way).
- A failed submission normally leaves ``chatbot_state`` untouched (the
  state-sync step after the chat function does not run when it raises),
  but the browser path appends the user bubble to the chatbot *before*
  the chat function runs, so a dangling user entry can reach the next
  call. ``make_respond`` therefore drops trailing history entries with
  role ``"user"`` and no assistant reply before converting history, so a
  failed message can never leak into the next turn.
"""

import math
from collections.abc import Callable, Iterator
from pathlib import Path

import gradio as gr
from gradio.events import Dependency
from gradio.utils import get_upload_folder

from meltchat.backends.base import Backend, BackendInputError
from meltchat.conversation import GenerationParams
from meltchat.history import history_to_turns
from meltchat.segments import Segment, SegmentError, SegmentLibrary


def _seed_or_none(seed: float | str | None) -> int | None:
    """Normalise the seed field: blank (``None``/``""``/NaN) means ``None``."""
    if seed is None or seed == "" or (isinstance(seed, float) and math.isnan(seed)):
        return None
    return int(seed)


def _answered_history(history: list[dict]) -> list[dict]:
    """Return ``history`` without trailing unanswered user entries.

    A trailing ``"user"`` entry with no assistant reply is the residue of a
    failed generation (Gradio appends the user bubble before calling the
    chat function). Dropping it keeps a failed message — its text and any
    audio — out of the next request.
    """
    kept = list(history or [])
    while kept:
        last = kept[-1]
        role = last.get("role") if isinstance(last, dict) else getattr(last, "role", None)
        if role != "user":
            break
        kept.pop()
    return kept


def make_respond(backend: Backend) -> Callable:
    """Build the chat function passed to ``gr.ChatInterface`` for ``backend``.

    The returned callable takes ``(message, history, *additional_inputs)``
    with the additional inputs in ``build_app`` order (system prompt,
    ``do_sample``, ``temperature``, ``top_p``, ``top_k``, ``max_new_tokens``,
    ``repetition_penalty``, ``num_beams``, ``seed``). It converts history to
    turns at the backend's sampling rate and per-clip limit, then yields the
    backend's cumulative replies — except when ``num_beams > 1``, where it
    yields only the final reply. ``BackendInputError`` (empty message,
    unreadable or over-long audio, backend refusal) is raised as
    ``gr.Error`` so it is shown to the user instead of crashing the turn.
    """

    def respond(
        message: dict,
        history: list[dict],
        system_prompt: str,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        max_new_tokens: int,
        repetition_penalty: float,
        num_beams: int,
        seed: float | str | None,
    ) -> Iterator[str]:
        """Yield the reply for one turn; see ``make_respond`` for the contract."""
        params = GenerationParams(
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            num_beams=int(num_beams),
            seed=_seed_or_none(seed),
        )
        try:
            turns = history_to_turns(
                message,
                _answered_history(history),
                str(system_prompt or ""),
                backend.sampling_rate,
                backend.max_audio_seconds,
            )
            if params.num_beams > 1:
                reply = ""
                for chunk in backend.generate(turns, params):
                    reply = chunk
                yield reply
            else:
                yield from backend.generate(turns, params)
        except BackendInputError as e:
            raise gr.Error(str(e)) from e

    return respond


def _percent(value: float | None) -> str:
    """Render an error ratio as a percentage, or an em dash when it is absent."""
    return "—" if value is None else f"{value * 100:.1f}%"


def _metadata_markdown(segment: Segment) -> str:
    """Render one segment's metadata as a short Markdown block."""
    return (
        f"Dataset: {segment.dataset} | Language: {segment.language} | Split: {segment.split}\n\n"
        f"Duration: {segment.duration_sec:.2f} s | Cut ID: {segment.cut_id}\n\n"
        f"ASR `{segment.asr_model}` | WER {_percent(segment.wer)} | CER {_percent(segment.cer)}\n\n"
        f"Reference: {segment.reference}"
    )


def make_segment_loader(
    backend: Backend, segments: SegmentLibrary, temp_dir: str | Path
) -> Callable[[str, object], tuple[dict[str, object], str, str]]:
    """Build the side-panel handler that loads a random segment and attaches its WAV.

    The handler takes ``(dataset_value, current_textbox_value)``. It maps an
    empty or "Any dataset" choice to no dataset filter, asks ``segments`` for an
    eligible clip at the backend's sampling rate and per-clip limit, keeps any
    text already typed in the message box, and replaces its unsent files with
    the loaded clip. ``SegmentError`` is surfaced as ``gr.Error``. The three
    returned values update the message box, the audio player and the metadata
    panel, in that order.
    """

    def load_segment(dataset_value: str, current: object) -> tuple[dict[str, object], str, str]:
        """Load one segment; see ``make_segment_loader`` for the contract."""
        dataset = None if dataset_value in ("", None, "Any dataset") else dataset_value
        try:
            loaded = segments.load(
                dataset,
                temp_dir,
                sampling_rate=backend.sampling_rate,
                max_seconds=backend.max_audio_seconds,
            )
        except SegmentError as e:
            raise gr.Error(str(e)) from e

        if isinstance(current, dict):
            text = str(current.get("text") or "")
        elif isinstance(current, str):
            text = current
        else:
            text = ""
        wav_path = str(loaded.wav_path)
        return (
            {"text": text, "files": [wav_path]},
            wav_path,
            _metadata_markdown(loaded.segment),
        )

    return load_segment


def _restore_textbox_after_error() -> dict[str, object]:
    """Return an update restoring the editable message box and submit button."""
    return gr.update(interactive=True, submit_btn=True, stop_btn=False)


def _add_submit_error_recovery(ui: gr.ChatInterface) -> None:
    """Re-enable the message box when a ChatInterface submit turn fails.

    ``ChatInterface`` clears its textbox (``interactive=False``) and swaps the
    submit button for the stop button before calling the chat function; its
    success chain re-enables the box only when the call completes without
    raising. A visible ``gr.Error`` (for example an over-long clip or a
    backend refusal) therefore leaves the composer disabled. Every chat submit
    dependency gets a failure listener that restores the editable box. Must be
    called inside the ``ui`` Blocks context.
    """
    for dep_id, block_fn in list(ui.fns.items()):
        if getattr(block_fn.fn, "__name__", "") != "_submit_fn":
            continue
        Dependency(ui.textbox, {}, dep_id, None).failure(
            _restore_textbox_after_error,
            None,
            [ui.textbox],
            api_visibility="undocumented",
            show_progress="hidden",
            queue=False,
        )


def build_app(
    backend: Backend, defaults: GenerationParams, segments: SegmentLibrary | None = None
) -> gr.ChatInterface:
    """Build the chat UI for ``backend`` with ``defaults`` as the initial settings.

    The message box takes microphone recordings and audio uploads; the
    backend's preset prompts appear as labelled examples that fill the box
    without submitting; generation settings live in an open accordion. A
    right-hand side panel offers to load a random local segment and attach its
    clip to the unsent message. ``segments`` defaults to a library using the
    standard data roots.
    """
    segments = segments or SegmentLibrary()
    dataset_choices = ["Any dataset", *segments.datasets()]
    # get_upload_folder() honours GRADIO_TEMP_DIR when set and otherwise returns
    # Gradio's own upload folder, so staged WAVs are always served by the app.
    temp_dir = Path(get_upload_folder()) / "meltchat-segments"

    presets = backend.presets()
    description = backend.describe()
    notice = backend.notice()
    if notice:
        description = f"{description}\n\n{notice}"

    additional_inputs = [
        gr.Textbox(value="", label="System prompt (leave empty unless the model was trained with one)"),
        gr.Checkbox(value=defaults.do_sample, label="do_sample"),
        gr.Slider(0, 2, value=defaults.temperature, step=0.05, label="temperature"),
        gr.Slider(0, 1, value=defaults.top_p, step=0.01, label="top_p"),
        gr.Slider(0, 200, value=defaults.top_k, step=1, label="top_k"),
        gr.Slider(1, 2048, value=defaults.max_new_tokens, step=1, label="max_new_tokens"),
        gr.Slider(1.0, 2.0, value=defaults.repetition_penalty, step=0.01, label="repetition_penalty"),
        gr.Slider(1, 8, value=defaults.num_beams, step=1, label="num_beams"),
        gr.Number(value=defaults.seed, label="seed", precision=0),
    ]

    ui = gr.ChatInterface(
        fn=make_respond(backend),
        multimodal=True,
        textbox=gr.MultimodalTextbox(sources=["microphone", "upload"], file_types=["audio"]),
        additional_inputs=additional_inputs,
        additional_inputs_accordion=gr.Accordion(label="Generation settings", open=True),
        examples=[[{"text": p.text, "files": []}] for p in presets] if presets else None,
        example_labels=[p.label for p in presets] if presets else None,
        run_examples_on_click=False,
        cache_examples=False,
        title="MELT chat",
        description=description,
        api_name="chat",
    )

    with ui:
        with gr.Sidebar(label="Local audio segments", open=True, position="right"):
            dataset_dd = gr.Dropdown(choices=dataset_choices, value="Any dataset", label="Dataset")
            load_btn = gr.Button("Load random segment")
            segment_audio = gr.Audio(label="Segment audio", type="filepath", interactive=False)
            segment_meta = gr.Markdown(
                "No local segment data is available."
                if len(dataset_choices) == 1
                else "Load a random local Shar segment to preview it here."
            )
        load_btn.click(
            make_segment_loader(backend, segments, temp_dir),
            inputs=[dataset_dd, ui.textbox],
            outputs=[ui.textbox, segment_audio, segment_meta],
            api_name="load_random",
        )
        _add_submit_error_recovery(ui)

    return ui

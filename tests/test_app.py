"""Tests for ``meltchat.app`` (the chat UI) and its end-to-end behaviour.

Unit tests call ``make_respond`` directly (no browser). End-to-end tests launch
a real Gradio server running the echo backend on localhost and talk to it with
``gradio_client``; each test gets a fresh server (and therefore fresh session
state) via the ``live_echo_app`` fixture.
"""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import gradio as gr
import pytest
from gradio.utils import get_upload_folder
from gradio_client import Client, handle_file
from gradio_client.exceptions import AppError

from meltchat.__main__ import find_free_port
from meltchat.app import build_app, make_respond, make_segment_loader
from meltchat.backends.echo import EchoBackend
from meltchat.conversation import GenerationParams
from meltchat.segments import LoadedSegment, Segment, SegmentError, SegmentLibrary

#: Full ``additional_inputs`` values in ``build_app`` order (system prompt first),
#: matching ``GenerationParams()`` defaults.
DEFAULT_ARGS: tuple = ("", False, 0.7, 0.9, 50, 256, 1.0, 1, None)

_ARG_NAMES = (
    "system_prompt",
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "max_new_tokens",
    "repetition_penalty",
    "num_beams",
    "seed",
)


def args_with(**overrides: object) -> tuple:
    """Return ``DEFAULT_ARGS`` with the named settings replaced."""
    values = dict(zip(_ARG_NAMES, DEFAULT_ARGS, strict=True))
    values.update(overrides)
    return tuple(values[name] for name in _ARG_NAMES)


def _no_data_segments(tmp_path: Path) -> SegmentLibrary:
    """Return a real library whose roots do not exist (no cluster scan)."""
    return SegmentLibrary(
        shar_root=tmp_path / "no-shar",
        stats_root=tmp_path / "no-stats",
        asr_root=tmp_path / "no-asr",
    )


def _make_segment(**overrides: object) -> Segment:
    """Return a fully populated segment with optional field overrides."""
    segment = Segment(
        dataset="fleurs",
        language="en",
        split="test",
        cut_id="cut-123",
        duration_sec=2.5,
        reference="the quick brown fox",
        asr_model="parakeet-tdt-0.6b-v3",
        wer=0.125,
        cer=0.034,
        leaf="fleurs/en/test/0",
        row_index=7,
    )
    return replace(segment, **overrides)


class _FakeSegmentLibrary:
    """Duck-typed library: records load calls and returns a fixed segment."""

    def __init__(
        self,
        loaded: LoadedSegment | None = None,
        datasets: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        self.loaded = loaded
        self.dataset_names = list(datasets or [])
        self.error = error
        self.calls: list[dict] = []

    def datasets(self) -> list[str]:
        """Return the configured dataset names."""
        return list(self.dataset_names)

    def load(
        self,
        dataset: str | None,
        dest_dir: str | Path,
        *,
        sampling_rate: int,
        max_seconds: float | None,
    ) -> LoadedSegment:
        """Record the request, then return the fixed segment or raise."""
        self.calls.append(
            {
                "dataset": dataset,
                "dest_dir": dest_dir,
                "sampling_rate": sampling_rate,
                "max_seconds": max_seconds,
            }
        )
        if self.error is not None:
            raise SegmentError(self.error)
        assert self.loaded is not None
        return self.loaded


def _blocks_of_type(ui: gr.ChatInterface, name: str) -> list:
    """Return all blocks of a given class name in a built interface."""
    return [block for block in ui.blocks.values() if type(block).__name__ == name]


@pytest.fixture
def echo() -> EchoBackend:
    """Return a fresh echo backend (fake; no model)."""
    return EchoBackend({})


@pytest.fixture
def live_echo_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Launch ``build_app(EchoBackend({}), GenerationParams())`` on a free port.

    Yields the server URL; the server is closed after the test. A no-data
    segment library keeps the fixture away from real cluster data, and the
    scratch temp dir is restored after the test.
    """
    tmp_dir = Path("/mnt/scratch-artemis/giuseppe/melt-chat/gradio-tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_dir))
    port = find_free_port()
    ui = build_app(EchoBackend({}), GenerationParams(), segments=_no_data_segments(tmp_path))
    ui.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        ui.close()


def _predict(client: Client, text: str, files: list[Path], *args: object) -> dict:
    """Call the chat endpoint on ``client`` and return the echo payload as a dict."""
    message = {"text": text, "files": [handle_file(str(f)) for f in files]}
    result = client.predict(message, *args, api_name="/chat")
    return json.loads(result) if isinstance(result, str) else result


def test_respond_streams_echo_reply(echo: EchoBackend, wav_16k_mono_1s: Path) -> None:
    """``make_respond`` streams the backend reply; the last chunk carries the audio."""
    respond = make_respond(echo)
    out = list(respond({"text": "hi", "files": [str(wav_16k_mono_1s)]}, [], *DEFAULT_ARGS))
    assert json.loads(out[-1])["turns"][-1]["audio_seconds"] == [1.0]


def test_respond_maps_settings_to_params(echo: EchoBackend) -> None:
    """Additional-input values are mapped onto ``GenerationParams`` by position."""
    out = list(make_respond(echo)({"text": "x", "files": []}, [], *args_with(max_new_tokens=7, seed=3)))
    assert {"max_new_tokens": 7, "seed": 3}.items() <= json.loads(out[-1])["params"].items()


def test_blank_seed_means_none(echo: EchoBackend) -> None:
    """A blank seed field (``None`` or ``""``) maps to ``params.seed is None``."""
    for blank in (None, ""):
        out = list(make_respond(echo)({"text": "x", "files": []}, [], *args_with(seed=blank)))
        assert json.loads(out[-1])["params"]["seed"] is None
    out = list(make_respond(echo)({"text": "x", "files": []}, [], *args_with(seed=0)))
    assert json.loads(out[-1])["params"]["seed"] == 0


def test_respond_with_beams_yields_only_final(echo: EchoBackend) -> None:
    """With ``num_beams > 1`` there is no streaming: only the final reply is yielded."""
    out = list(make_respond(echo)({"text": "x", "files": []}, [], *args_with(num_beams=3)))
    assert len(out) == 1
    assert json.loads(out[0])["turns"][-1]["text"] == "x"


def test_respond_converts_backend_error_to_gradio_error(echo: EchoBackend) -> None:
    """A ``BackendInputError`` from the backend surfaces as ``gr.Error``, not raw."""
    with pytest.raises(gr.Error) as excinfo:
        list(make_respond(echo)({"text": "!fail", "files": []}, [], *DEFAULT_ARGS))
    assert "!fail" in str(excinfo.value)


def test_respond_unreadable_audio_is_named_in_error(echo: EchoBackend, not_audio_txt: Path) -> None:
    """Non-audio uploads are refused with a message naming the file (never silently dropped)."""
    with pytest.raises(gr.Error) as excinfo:
        list(make_respond(echo)({"text": "hi", "files": [str(not_audio_txt)]}, [], *DEFAULT_ARGS))
    assert not_audio_txt.name in str(excinfo.value)


def test_respond_empty_message_refused(echo: EchoBackend) -> None:
    """An empty message (no text, no files) is refused visibly before the backend."""
    with pytest.raises(gr.Error, match="empty"):
        list(make_respond(echo)({"text": "", "files": []}, [], *DEFAULT_ARGS))


def test_unanswered_history_entry_does_not_leak(echo: EchoBackend) -> None:
    """A dangling user entry in history (failed turn) is dropped before the backend sees it."""
    history = [{"role": "user", "content": "!fail"}]
    out = list(make_respond(echo)({"text": "ok", "files": []}, history, *DEFAULT_ARGS))
    assert json.loads(out[-1])["turns"] == [{"role": "user", "text": "ok", "audio_seconds": []}]


def test_build_app_has_no_family_names() -> None:
    """``app.py`` must never mention a model family by name (family-neutral seam)."""
    src = Path("meltchat/app.py").read_text()
    low = src.lower().replace("meltchat", "").replace("melt chat", "")
    assert not any(name in low for name in ("melt", "fondue", "smurf"))


def test_build_app_structure_and_defaults(tmp_path: Path) -> None:
    """``build_app`` wires textbox, examples, accordion and defaults as specified."""
    defaults = GenerationParams(max_new_tokens=7, do_sample=True, temperature=0.3, seed=42)
    ui = build_app(EchoBackend({}), defaults, segments=_no_data_segments(tmp_path))
    assert ui.title == "MELT chat"
    assert "echo backend (fake; no model loaded)" in (ui.description or "")

    assert ui.textbox.sources == ["microphone", "upload"]
    assert ui.textbox.file_types == ["audio"]

    assert ui.run_examples_on_click is False
    assert ui.cache_examples is False
    assert [m["text"] for m in ui.examples_messages] == [p.text for p in EchoBackend({}).presets()]
    assert [m["display_text"] for m in ui.examples_messages] == [p.label for p in EchoBackend({}).presets()]

    assert ui.additional_inputs_accordion_params["label"] == "Generation settings"
    assert ui.additional_inputs_accordion_params["open"] is True
    inputs = ui.additional_inputs
    assert [type(c).__name__ for c in inputs] == [
        "Textbox",
        "Checkbox",
        "Slider",
        "Slider",
        "Slider",
        "Slider",
        "Slider",
        "Slider",
        "Number",
    ]
    assert inputs[0].label == "System prompt (leave empty unless the model was trained with one)"
    assert inputs[0].value == ""
    assert inputs[1].value is True
    assert inputs[2].value == 0.3 and inputs[2].minimum == 0 and inputs[2].maximum == 2
    assert inputs[5].value == 7  # max_new_tokens slider carries the profile default
    assert inputs[8].value == 42  # seed number carries the profile default


def test_e2e_two_turns_with_audio(live_echo_app: str, wav_16k_mono_1s: Path) -> None:
    """Turn 2 still carries turn 1's clip: earlier-turn audio is sent, in order."""
    client = Client(live_echo_app)
    first = _predict(client, "Transcribe the following English audio:", [wav_16k_mono_1s], *DEFAULT_ARGS)
    assert first["turns"] == [
        {
            "role": "user",
            "text": "Transcribe the following English audio:",
            "audio_seconds": [1.0],
        }
    ]
    second = _predict(client, "Thanks.", [], *DEFAULT_ARGS)
    assert [t["role"] for t in second["turns"]] == ["user", "assistant", "user"]
    assert second["turns"][0]["audio_seconds"] == [1.0]
    assert json.loads(second["turns"][1]["text"]) == first  # assistant reply is turn 1's payload
    assert second["turns"][2] == {"role": "user", "text": "Thanks.", "audio_seconds": []}


def test_e2e_audio_only_message(live_echo_app: str, wav_16k_mono_1s: Path) -> None:
    """An audio-only message (mic-style: clip, no text) reaches the backend as one turn."""
    client = Client(live_echo_app)
    payload = _predict(client, "", [wav_16k_mono_1s], *DEFAULT_ARGS)
    assert payload["turns"] == [{"role": "user", "text": "", "audio_seconds": [1.0]}]


def test_e2e_failed_message_does_not_leak(live_echo_app: str) -> None:
    """After a failed generation, the failed user message is absent from the next turn."""
    client = Client(live_echo_app)
    with pytest.raises(AppError, match="!fail"):
        _predict(client, "!fail", [], *DEFAULT_ARGS)
    payload = _predict(client, "ok", [], *DEFAULT_ARGS)
    assert payload["turns"] == [{"role": "user", "text": "ok", "audio_seconds": []}]


def test_e2e_empty_message_refused(live_echo_app: str) -> None:
    """An empty message is refused visibly and no empty user turn reaches the backend."""
    client = Client(live_echo_app)
    with pytest.raises(AppError, match="empty"):
        _predict(client, "", [], *DEFAULT_ARGS)
    payload = _predict(client, "ok", [], *DEFAULT_ARGS)
    assert payload["turns"] == [{"role": "user", "text": "ok", "audio_seconds": []}]


def test_make_segment_loader_attaches_clip_and_preserves_text(
    echo: EchoBackend, wav_16k_mono_1s: Path, tmp_path: Path
) -> None:
    """Loading a segment replaces unsent files but keeps the typed text."""
    library = _FakeSegmentLibrary(loaded=LoadedSegment(_make_segment(), wav_16k_mono_1s))
    dest_dir = tmp_path / "segments"
    handler = make_segment_loader(echo, library, dest_dir)

    textbox, audio, meta = handler("fleurs", {"text": "Translate this", "files": ["/old.wav"]})

    assert textbox == {"text": "Translate this", "files": [str(wav_16k_mono_1s)]}
    assert audio == str(wav_16k_mono_1s)
    for fragment in (
        "fleurs",
        "Language: en",
        "Split: test",
        "2.50 s",
        "Cut ID: cut-123",
        "ASR `parakeet-tdt-0.6b-v3`",
        "WER 12.5%",
        "CER 3.4%",
        "the quick brown fox",
    ):
        assert fragment in meta
    assert library.calls == [
        {
            "dataset": "fleurs",
            "dest_dir": dest_dir,
            "sampling_rate": echo.sampling_rate,
            "max_seconds": echo.max_audio_seconds,
        }
    ]


def test_make_segment_loader_any_dataset_maps_to_none_and_blank_metrics(
    echo: EchoBackend, wav_16k_mono_1s: Path, tmp_path: Path
) -> None:
    """The 'Any dataset' choice maps to None; a missing WER renders as an em dash."""
    segment = _make_segment(wer=None, cer=0.034)
    library = _FakeSegmentLibrary(loaded=LoadedSegment(segment, wav_16k_mono_1s))
    handler = make_segment_loader(echo, library, tmp_path / "segments")

    textbox, _audio, meta = handler("Any dataset", "typed text")

    assert library.calls[0]["dataset"] is None
    assert textbox == {"text": "typed text", "files": [str(wav_16k_mono_1s)]}
    assert "WER —" in meta
    assert "CER 3.4%" in meta
    for blank in ("", None):
        handler(blank, {"text": "", "files": []})
        assert library.calls[-1]["dataset"] is None


def test_make_segment_loader_converts_segment_error_to_gradio_error(
    echo: EchoBackend, tmp_path: Path
) -> None:
    """A ``SegmentError`` surfaces as ``gr.Error`` with the original message."""
    library = _FakeSegmentLibrary(error="no eligible segment")
    handler = make_segment_loader(echo, library, tmp_path / "segments")

    with pytest.raises(gr.Error, match="no eligible segment"):
        handler("fleurs", {"text": "x", "files": []})


def test_build_app_adds_segment_sidebar_and_dropdown(tmp_path: Path) -> None:
    """``build_app`` adds the segment sidebar while keeping the chat structure."""
    library = _FakeSegmentLibrary(datasets=["fleurs", "librispeech"])
    ui = build_app(EchoBackend({}), GenerationParams(), segments=library)

    sidebars = _blocks_of_type(ui, "Sidebar")
    assert len(sidebars) == 1
    assert sidebars[0].label == "Local audio segments"

    dropdowns = _blocks_of_type(ui, "Dropdown")
    assert len(dropdowns) == 1
    assert [choice[1] for choice in dropdowns[0].choices] == ["Any dataset", "fleurs", "librispeech"]
    assert dropdowns[0].value == "Any dataset"

    buttons = [b for b in _blocks_of_type(ui, "Button") if b.value == "Load random segment"]
    assert len(buttons) == 1

    audios = _blocks_of_type(ui, "Audio")
    assert len(audios) == 1
    assert audios[0].label == "Segment audio"
    assert audios[0].type == "filepath"
    assert audios[0].interactive is False

    expected_hint = "Load a random local Shar segment to preview it here."
    markdowns = [m for m in _blocks_of_type(ui, "Markdown") if m.value == expected_hint]
    assert len(markdowns) == 1

    # The pre-existing structure assertions still hold with the sidebar present.
    assert [type(c).__name__ for c in ui.additional_inputs] == [
        "Textbox",
        "Checkbox",
        "Slider",
        "Slider",
        "Slider",
        "Slider",
        "Slider",
        "Slider",
        "Number",
    ]
    assert ui.api_name == "chat"


def test_build_app_with_no_segment_data_shows_hint(tmp_path: Path) -> None:
    """With no datasets the sidebar is still present but explains why it is empty."""
    ui = build_app(EchoBackend({}), GenerationParams(), segments=_no_data_segments(tmp_path))

    sidebars = _blocks_of_type(ui, "Sidebar")
    assert len(sidebars) == 1
    dropdowns = _blocks_of_type(ui, "Dropdown")
    assert [choice[1] for choice in dropdowns[0].choices] == ["Any dataset"]
    markdowns = [m for m in _blocks_of_type(ui, "Markdown") if m.value == "No local segment data is available."]
    assert len(markdowns) == 1


def test_e2e_two_turns_each_with_audio_clip(
    live_echo_app: str, wav_16k_mono_1s: Path, wav_48k_stereo_2s: Path
) -> None:
    """Each turn can carry its own clip, and turn 1's clip survives into turn 2."""
    client = Client(live_echo_app)
    first = _predict(client, "Transcribe:", [wav_16k_mono_1s], *DEFAULT_ARGS)
    assert first["turns"] == [{"role": "user", "text": "Transcribe:", "audio_seconds": [1.0]}]

    second = _predict(client, "Now the other one:", [wav_48k_stereo_2s], *DEFAULT_ARGS)
    assert [t["role"] for t in second["turns"]] == ["user", "assistant", "user"]
    assert second["turns"][0]["audio_seconds"] == [1.0]
    assert second["turns"][2] == {"role": "user", "text": "Now the other one:", "audio_seconds": [2.0]}


def test_build_app_segment_temp_dir_uses_gradio_upload_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Staged WAVs follow Gradio's served upload folder, with or without the env var."""
    import meltchat.app as app_module

    captured: list[Path] = []
    real_loader = app_module.make_segment_loader

    def _capture(backend: object, segments: object, temp_dir: str | Path) -> object:
        """Record the temp dir build_app passes to the side-panel handler."""
        captured.append(Path(temp_dir))
        return real_loader(backend, segments, temp_dir)

    monkeypatch.setattr(app_module, "make_segment_loader", _capture)
    monkeypatch.delenv("GRADIO_TEMP_DIR", raising=False)
    build_app(EchoBackend({}), GenerationParams(), segments=_FakeSegmentLibrary())
    assert captured == [Path(get_upload_folder()) / "meltchat-segments"]

    scratch = Path("/mnt/scratch-artemis/giuseppe/melt-chat/gradio-tmp")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(scratch))
    build_app(EchoBackend({}), GenerationParams(), segments=_FakeSegmentLibrary())
    assert captured[-1] == scratch / "meltchat-segments"


def test_e2e_load_random_event_attaches_to_textbox(
    wav_16k_mono_1s: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The load_random endpoint returns text, an attached clip and metadata."""
    scratch = Path("/mnt/scratch-artemis/giuseppe/melt-chat/gradio-tmp")
    scratch.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(scratch))
    staging = scratch / "e2e-segment.wav"
    shutil.copyfile(wav_16k_mono_1s, staging)

    library = _FakeSegmentLibrary(
        loaded=LoadedSegment(_make_segment(cut_id="e2e-cut"), staging),
        datasets=["fleurs"],
    )
    port = find_free_port()
    ui = build_app(EchoBackend({}), GenerationParams(), segments=library)
    ui.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True)
    try:
        client = Client(f"http://127.0.0.1:{port}")
        result = client.predict("Any dataset", {"text": "typed text", "files": []}, api_name="/load_random")
        assert len(result) == 3
        textbox, audio, meta = result
        assert textbox["text"] == "typed text"
        assert len(textbox["files"]) == 1
        assert Path(textbox["files"][0]).exists()
        assert Path(audio).exists()
        assert "e2e-cut" in meta
        assert library.calls[0]["dataset"] is None
    finally:
        ui.close()


def test_build_app_recovers_textbox_after_submit_errors(tmp_path: Path) -> None:
    """Every chat submit chain has a failure handler re-enabling the textbox and submit button."""
    library = _FakeSegmentLibrary()
    ui = build_app(EchoBackend({}), GenerationParams(), segments=library)

    submit_ids = {
        dep_id
        for dep_id, block_fn in ui.fns.items()
        if getattr(block_fn.fn, "__name__", "") == "_submit_fn"
    }
    assert len(submit_ids) >= 1
    failures = [
        block_fn
        for block_fn in ui.fns.values()
        if block_fn.trigger_only_on_failure and ui.textbox in block_fn.outputs
    ]
    assert {block_fn.trigger_after for block_fn in failures} >= submit_ids
    for block_fn in failures:
        update = block_fn.fn()
        assert update["interactive"] is True
        assert update["submit_btn"] is True
        assert update["stop_btn"] is False

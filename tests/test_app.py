"""Tests for ``meltchat.app`` (the chat UI) and its end-to-end behaviour.

Unit tests call ``make_respond`` directly (no browser). End-to-end tests launch
a real Gradio server running the echo backend on localhost and talk to it with
``gradio_client``; each test gets a fresh server (and therefore fresh session
state) via the ``live_echo_app`` fixture.
"""

import json
import os
from pathlib import Path

import gradio as gr
import pytest
from gradio_client import Client, handle_file
from gradio_client.exceptions import AppError

from meltchat.__main__ import find_free_port
from meltchat.app import build_app, make_respond
from meltchat.backends.echo import EchoBackend
from meltchat.conversation import GenerationParams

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


@pytest.fixture
def echo() -> EchoBackend:
    """Return a fresh echo backend (fake; no model)."""
    return EchoBackend({})


@pytest.fixture
def live_echo_app():
    """Launch ``build_app(EchoBackend({}), GenerationParams())`` on a free port.

    Yields the server URL; the server is closed after the test.
    """
    tmp_dir = Path("/mnt/scratch-artemis/giuseppe/melt-chat/gradio-tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("GRADIO_TEMP_DIR", str(tmp_dir))
    port = find_free_port()
    ui = build_app(EchoBackend({}), GenerationParams())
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


def test_build_app_structure_and_defaults() -> None:
    """``build_app`` wires textbox, examples, accordion and defaults as specified."""
    defaults = GenerationParams(max_new_tokens=7, do_sample=True, temperature=0.3, seed=42)
    ui = build_app(EchoBackend({}), defaults)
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

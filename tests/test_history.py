"""Tests for ``meltchat.history.history_to_turns``.

History fixtures in ``tests/fixtures/`` use the normalized shape Gradio 6.33.1
produces: ``ChatInterface._message_as_message_dict`` (``gradio/chat_interface.py``)
stores one multimodal message as one ``{"role", "content"}`` entry (files first,
then text), and ``Chatbot.preprocess`` (``gradio/components/chatbot.py``) normalizes
content items to ``{"type": "file", "file": {...}}`` / ``{"type": "text", "text": ...}``.
See ``tests/fixtures/README.md``.
"""

import json
import re
from pathlib import Path

import pytest

from meltchat.backends.base import BackendInputError
from meltchat.history import history_to_turns

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLING_RATE = 16000
MAX_SECONDS = 30.0


def _substitute(value: object, replacements: dict[str, Path]) -> object:
    """Recursively replace placeholder path strings in loaded fixture JSON."""
    if isinstance(value, str) and value in replacements:
        return str(replacements[value])
    if isinstance(value, list):
        return [_substitute(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _substitute(item, replacements) for key, item in value.items()}
    return value


def _load_history(name: str, clip_a: Path, clip_b: Path) -> list[dict]:
    """Load a history fixture, substituting the clip placeholder paths."""
    raw = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return _substitute(raw, {"__CLIP_A__": clip_a, "__CLIP_B__": clip_b})  # type: ignore[return-value]


def test_multi_turn_keeps_earlier_audio_in_order(wav_16k_mono_1s: Path, wav_48k_stereo_2s: Path) -> None:
    """Turn 1 (text + clip A) audio is still sent, in order, on turn 3 (text + clip B)."""
    history = _load_history("history_multi_turn.json", wav_16k_mono_1s, wav_48k_stereo_2s)
    new_message = {"text": "And this one?", "files": [str(wav_48k_stereo_2s)]}
    turns = history_to_turns(new_message, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert [t.role for t in turns] == ["user", "assistant", "user"]
    assert len(turns[0].audio) == 1 and len(turns[2].audio) == 1
    assert turns[0].text == "Transcribe the following English audio:"
    assert turns[1].text == "The first transcript."
    assert turns[2].text == "And this one?"
    # Clip A is 1 s and clip B is 2 s at 16 kHz, so order is checkable.
    assert len(turns[0].audio[0]) == 16000
    assert abs(len(turns[2].audio[0]) - 32000) <= 16


def test_text_and_audio_of_one_message_form_one_turn(wav_16k_mono_1s: Path, wav_48k_stereo_2s: Path) -> None:
    """One multimodal history entry becomes one user Turn carrying text and its clip."""
    history = _load_history("history_text_and_audio.json", wav_16k_mono_1s, wav_48k_stereo_2s)
    turns = history_to_turns({"text": "Thanks.", "files": []}, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert [t.role for t in turns] == ["user", "user"]
    assert turns[0].text == "Transcribe the following English audio:"
    assert len(turns[0].audio) == 1
    assert turns[1].text == "Thanks." and turns[1].audio == []


def test_audio_only_message_has_empty_text(wav_16k_mono_1s: Path, wav_48k_stereo_2s: Path) -> None:
    """An audio-only message (history entry or new message) yields Turn text ``""``."""
    history = _load_history("history_audio_only.json", wav_16k_mono_1s, wav_48k_stereo_2s)
    turns = history_to_turns({"text": "", "files": [str(wav_48k_stereo_2s)]}, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert turns[0].role == "user" and turns[0].text == "" and len(turns[0].audio) == 1
    assert turns[1].role == "user" and turns[1].text == "" and len(turns[1].audio) == 1


def test_two_clips_in_one_message_kept_in_order(wav_16k_mono_1s: Path, wav_48k_stereo_2s: Path) -> None:
    """Two clips in one message stay in upload order (lengths differ: 1 s then 2 s)."""
    history = _load_history("history_two_clips.json", wav_16k_mono_1s, wav_48k_stereo_2s)
    turns = history_to_turns({"text": "Done?", "files": []}, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert len(turns[0].audio) == 2
    assert len(turns[0].audio[0]) == 16000
    assert abs(len(turns[0].audio[1]) - 32000) <= 16


def test_text_only_history(wav_16k_mono_1s: Path, wav_48k_stereo_2s: Path) -> None:
    """Text-only history entries keep their text and carry no audio."""
    history = _load_history("history_text_only.json", wav_16k_mono_1s, wav_48k_stereo_2s)
    turns = history_to_turns({"text": "Another question", "files": []}, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert [(t.role, t.text) for t in turns] == [
        ("user", "Hello"),
        ("assistant", "Hi there."),
        ("user", "Another question"),
    ]
    assert all(t.audio == [] for t in turns)


def test_system_prompt_prepended_only_when_nonblank(wav_16k_mono_1s: Path, wav_48k_stereo_2s: Path) -> None:
    """A blank system prompt adds no system turn; a nonblank one is prepended verbatim."""
    new_message = {"text": "Hello", "files": []}
    turns = history_to_turns(new_message, [], "  ", SAMPLING_RATE, MAX_SECONDS)
    assert [t.role for t in turns] == ["user"]
    turns = history_to_turns(new_message, [], "You are a transcriber.", SAMPLING_RATE, MAX_SECONDS)
    assert turns[0].role == "system" and turns[0].text == "You are a transcriber."
    assert [t.role for t in turns] == ["system", "user"]


def test_empty_message_rejected() -> None:
    """A new message with no text (after strip) and no files is refused visibly."""
    with pytest.raises(BackendInputError, match="empty"):
        history_to_turns({"text": "  ", "files": []}, [], "", SAMPLING_RATE, MAX_SECONDS)


def test_new_message_none_text_rejected_as_empty() -> None:
    """A new message with ``text=None`` and no files is empty, not ``"None"``."""
    with pytest.raises(BackendInputError, match="empty"):
        history_to_turns({"text": None, "files": []}, [], "", SAMPLING_RATE, MAX_SECONDS)


def test_history_none_text_item_does_not_inject_none() -> None:
    """A history text item with ``text=None`` contributes no text (never ``"None"``)."""
    history = [{"role": "user", "content": [{"type": "text", "text": None}]}]
    turns = history_to_turns({"text": "hi", "files": []}, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert [(t.role, t.text) for t in turns] == [("user", "hi")]
    assert all("None" not in t.text for t in turns)


def test_history_none_text_value_does_not_inject_none() -> None:
    """An untyped history item ``{"text": None}`` contributes no text either."""
    history = [{"role": "assistant", "content": [{"text": None}]}]
    turns = history_to_turns({"text": "hi", "files": []}, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert [(t.role, t.text) for t in turns] == [("user", "hi")]
    assert all("None" not in t.text for t in turns)


def test_non_audio_file_rejected(not_audio_txt: Path) -> None:
    """A non-audio upload is rejected naming the file, never replied to without it."""
    with pytest.raises(BackendInputError, match=re.escape(not_audio_txt.name)):
        history_to_turns({"text": "hi", "files": [str(not_audio_txt)]}, [], "", SAMPLING_RATE, MAX_SECONDS)


def test_non_audio_file_in_history_rejected(not_audio_txt: Path) -> None:
    """A non-audio file recorded in history is rejected too, naming the file."""
    history = [
        {
            "role": "user",
            "content": [{"file": {"path": str(not_audio_txt)}, "type": "file"}, {"text": "x", "type": "text"}],
        }
    ]
    with pytest.raises(BackendInputError, match=re.escape(not_audio_txt.name)):
        history_to_turns({"text": "hi", "files": []}, history, "", SAMPLING_RATE, MAX_SECONDS)


def test_unnormalized_history_shape_accepted(wav_16k_mono_1s: Path) -> None:
    """The pre-normalization MessageDict shape (``_stream_fn`` output) also converts.

    ``ChatInterface._message_as_message_dict`` stores files as ``{"path": ...}``
    dicts and text as a bare string in one content list, and assistant replies
    as ``{"role": "assistant", "content": <str>}``. ``history_to_turns`` must
    handle that shape as well as the normalized one in the JSON fixtures.
    """
    history = [
        {"role": "user", "content": [{"path": str(wav_16k_mono_1s)}, "Transcribe the following English audio:"]},
        {"role": "assistant", "content": "The first transcript."},
    ]
    new_message = {"text": "Next", "files": []}
    turns = history_to_turns(new_message, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert [t.role for t in turns] == ["user", "assistant", "user"]
    assert turns[0].text == "Transcribe the following English audio:"
    assert len(turns[0].audio) == 1 and len(turns[0].audio[0]) == 16000
    assert turns[1].text == "The first transcript."


def test_tuple_file_content_accepted(wav_16k_mono_1s: Path) -> None:
    """Tuple file content ``(path,)`` (``_process_example`` form) is read as a clip."""
    history = [{"role": "user", "content": (str(wav_16k_mono_1s),)}]
    turns = history_to_turns({"text": "Next", "files": []}, history, "", SAMPLING_RATE, MAX_SECONDS)
    assert len(turns[0].audio) == 1 and len(turns[0].audio[0]) == 16000


def test_dict_file_entries_in_new_message(wav_16k_mono_1s: Path) -> None:
    """FileData-dict file entries in the new message (API path) resolve via ``path``."""
    new_message = {"text": "", "files": [{"path": str(wav_16k_mono_1s)}]}
    turns = history_to_turns(new_message, [], "", SAMPLING_RATE, MAX_SECONDS)
    assert turns[0].role == "user" and turns[0].text == "" and len(turns[0].audio) == 1

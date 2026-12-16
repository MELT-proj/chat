"""Gradio ``ChatInterface`` message + history -> family-neutral ``list[Turn]``.

Shapes handled (Gradio 6.33.1, checked in the installed package):

- The new message is ``MultimodalTextbox.preprocess`` output
  (``gradio/components/multimodal_textbox.py``): ``{"text": str, "files": [path, ...]}``,
  where a file entry may also be a ``FileData`` dict carrying ``"path"``.
- History entries reach the chat function via ``chatbot_state``
  (``gradio/chat_interface.py``, ``ChatInterface._setup_events``). A multimodal
  message is stored as ONE entry by ``_message_as_message_dict``: content is the
  files first (``{"path": ...}`` dicts), then the text as a bare string (omitted
  when empty); a string assistant reply is stored as ``{"content": <str>}``.
  After a ``Chatbot.postprocess``/``preprocess`` round-trip
  (``gradio/components/chatbot.py``) entries are normalized: content items are
  ``{"type": "file", "file": {..., "path": ...}}`` or
  ``{"type": "text", "text": ...}``. Both the normalized and the raw
  ``MessageDict`` forms are accepted here, so a message's text and clips always
  form exactly one ``Turn`` — no same-role merging is needed.

Audio files are re-read from disk with ``load_audio`` on every call, so an
unreadable or non-audio upload (in the new message or in history) raises
``BackendInputError`` naming the file instead of being silently dropped.
"""

from collections.abc import Iterable

import numpy as np

from meltchat.audio import load_audio
from meltchat.backends.base import BackendInputError
from meltchat.conversation import Turn

_ROLES = ("system", "user", "assistant")


def history_to_turns(
    message: dict,
    history: list[dict],
    system_prompt: str,
    sampling_rate: int,
    max_seconds: float | None,
) -> list[Turn]:
    """Convert a new multimodal message and prior history to ``Turn`` objects.

    The result starts with ``Turn("system", system_prompt)`` when
    ``system_prompt.strip()`` is non-empty, then one ``Turn`` per history entry
    in order, ending with the new user message. Each entry's clips are loaded
    with ``load_audio`` (in order) at ``sampling_rate``.

    Raises:
        BackendInputError: If the new message is empty (no text after strip and
            no files), if any file cannot be decoded as audio, or if a history
            entry has an unsupported role. The message names the problem file
            where one is involved.
    """
    text, files = _new_message_parts(message)
    if not text.strip() and not files:
        raise BackendInputError("empty message: please type something or attach an audio file")

    turns: list[Turn] = []
    if system_prompt.strip():
        turns.append(Turn("system", system_prompt))
    for entry in history or []:
        turn = _entry_to_turn(entry, sampling_rate, max_seconds)
        if turn is not None:
            turns.append(turn)
    turns.append(Turn("user", text, [_load_file(f, sampling_rate, max_seconds) for f in files]))
    return turns


def _new_message_parts(message: dict) -> tuple[str, list[object]]:
    """Split a new-message ``dict`` into ``(text, file entries)``.

    A bare string message (non-multimodal fallback) is treated as text-only.
    File entries that are ``None`` or empty strings are dropped.
    """
    if isinstance(message, str):
        return message, []
    text = message.get("text", "")
    if not isinstance(text, str):
        text = ""
    files = [f for f in (message.get("files") or []) if f is not None and f != ""]
    return text, list(files)


def _entry_to_turn(entry: dict, sampling_rate: int, max_seconds: float | None) -> Turn | None:
    """Convert one history entry to a ``Turn``, or ``None`` if it carries nothing."""
    role = entry.get("role", "user")
    if role not in _ROLES:
        raise BackendInputError(f"unsupported role in chat history: {role!r}")
    texts, files = _content_parts(entry.get("content"))
    text = "\n".join(t for t in texts if t)
    audio = [_load_file(f, sampling_rate, max_seconds) for f in files]
    if not text and not audio:
        return None
    return Turn(role, text, audio)


def _content_parts(content: object) -> tuple[list[str], list[object]]:
    """Split message content into ``(texts, file entries)``, preserving order.

    Accepts a bare string, a single item, or a list/tuple of items in either
    the raw ``MessageDict`` form (strings and ``{"path": ...}`` dicts) or the
    normalized form (``{"type": "text", ...}`` / ``{"type": "file", ...}``).
    Component items are ignored: this app's replies are plain text.
    """
    if content is None:
        return [], []
    if isinstance(content, str):
        return [content], []
    if isinstance(content, tuple):
        # A tuple content item is a file: ``(path,)`` or ``(path, alt_text)``
        # (see ``Chatbot._create_file_message`` in ``gradio/components/chatbot.py``).
        if content and isinstance(content[0], (str, dict)):
            return [], [content[0]]
        return _content_parts(list(content))
    if isinstance(content, list):
        texts: list[str] = []
        files: list[object] = []
        for item in content:
            item_texts, item_files = _content_parts(item)
            texts.extend(item_texts)
            files.extend(item_files)
        return texts, files
    if isinstance(content, dict):
        return _dict_content_part(content)
    if isinstance(content, Iterable):
        texts, files = [], []
        for item in content:
            item_texts, item_files = _content_parts(item)
            texts.extend(item_texts)
            files.extend(item_files)
        return texts, files
    return [], []


def _dict_content_part(item: dict) -> tuple[list[str], list[object]]:
    """Classify one dict content item as text, file, or (ignored) component."""
    kind = item.get("type")
    if kind == "text":
        text = item.get("text", "")
        return [text if isinstance(text, str) else ""], []
    if kind == "file":
        return [], [item.get("file", item)]
    if kind == "component":
        return [], []
    if "path" in item:
        return [], [item]
    if "file" in item:
        return [], [item["file"]]
    if "text" in item:
        text = item["text"]
        return [text if isinstance(text, str) else ""], []
    return [], []


def _file_path(file_entry: object) -> str:
    """Resolve a file entry (path string or FileData-style dict) to a path."""
    if isinstance(file_entry, str):
        return file_entry
    if isinstance(file_entry, dict):
        path = file_entry.get("path")
        if isinstance(path, str) and path:
            return path
        nested = file_entry.get("file")
        if isinstance(nested, dict):
            nested_path = nested.get("path")
            if isinstance(nested_path, str) and nested_path:
                return nested_path
    raise BackendInputError(f"could not read {file_entry!r}: no file path given")


def _load_file(file_entry: object, sampling_rate: int, max_seconds: float | None) -> np.ndarray:
    """Load one file entry as audio; ``load_audio`` errors name the file."""
    return load_audio(_file_path(file_entry), sampling_rate, max_seconds)

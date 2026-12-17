"""Tests for backend registry and the echo backend."""

import json
import sys

import numpy as np
import pytest

from meltchat.backends import BACKENDS, load_backend
from meltchat.backends.base import BackendInputError
from meltchat.conversation import GenerationParams, Turn


def test_registry_lists_melt_and_echo() -> None:
    """Registry lists at least melt and echo."""
    assert set(BACKENDS) >= {"melt", "echo"}


def test_unknown_backend_names_known_ones() -> None:
    """Loading an unknown backend raises ValueError naming the known ones."""
    with pytest.raises(ValueError, match="echo"):
        load_backend("nope", {})


def test_registry_import_is_lazy() -> None:
    """Importing the registry must not import torch."""
    import meltchat.backends  # noqa

    assert "torch" not in sys.modules


def test_echo_reports_turns_and_params() -> None:
    """Echo backend streams a cumulative JSON payload describing turns and params."""
    b = load_backend("echo", {})
    turns = [Turn("user", "hi", [np.zeros(16000, dtype=np.float32)])]
    chunks = list(b.generate(turns, GenerationParams(max_new_tokens=5)))
    assert len(chunks) >= 2 and chunks[-1].startswith(chunks[0])  # streams cumulatively
    payload = json.loads(chunks[-1])
    assert payload["turns"] == [{"role": "user", "text": "hi", "audio_seconds": [1.0]}]
    assert payload["params"]["max_new_tokens"] == 5


def test_echo_raises_input_error_on_fail_marker() -> None:
    """Echo backend raises BackendInputError when a user turn is exactly "!fail"."""
    with pytest.raises(BackendInputError):
        list(load_backend("echo", {}).generate([Turn("user", "!fail")], GenerationParams()))

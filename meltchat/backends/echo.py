"""A fake backend for UI dev and tests (no torch, no model)."""

import dataclasses
import json
from collections.abc import Iterator

from meltchat.backends.base import Backend, BackendInputError
from meltchat.conversation import GenerationParams, Preset, Turn


class EchoBackend(Backend):
    """Echo backend: streams a JSON payload describing the turns it received."""

    name = "echo"
    sampling_rate = 16000
    max_audio_seconds = 30.0

    def generate(self, turns: list[Turn], params: GenerationParams) -> Iterator[str]:
        """Yield a cumulative payload; raise on a user turn of exactly ``"!fail"``."""
        for turn in turns:
            if turn.role == "user" and turn.text == "!fail":
                raise BackendInputError("Echo backend received the '!fail' marker.")
        payload = json.dumps(
            {
                "turns": [
                    {
                        "role": turn.role,
                        "text": turn.text,
                        "audio_seconds": [round(len(a) / self.sampling_rate, 2) for a in turn.audio],
                    }
                    for turn in turns
                ],
                "params": dataclasses.asdict(params),
            }
        )
        yield payload[: len(payload) // 2]
        yield payload

    def presets(self) -> list[Preset]:
        """Return the two canned example prompts."""
        return [
            Preset("Transcribe (en)", "Transcribe the following English audio:"),
            Preset("Translate → it", "Translate the following audio into Italian:"),
        ]

    def describe(self) -> str:
        """Return a one-line description of this fake backend."""
        return "echo backend (fake; no model loaded)"

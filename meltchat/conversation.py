"""Family-neutral conversation and generation types (no torch, no gradio)."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Turn:
    """One conversational turn.

    ``role`` is one of ``"system"``, ``"user"``, ``"assistant"``. ``audio``
    holds float32 mono clips at the backend's sampling rate, in order,
    placed after ``text``.
    """

    role: str
    text: str = ""
    audio: list[np.ndarray] = field(default_factory=list)


@dataclass
class GenerationParams:
    """Generation settings, family-neutral."""

    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.0
    num_beams: int = 1
    seed: int | None = None

    def to_hf_kwargs(self) -> dict[str, object]:
        """Return HuggingFace ``generate`` kwargs for these params.

        Always includes ``max_new_tokens``, ``do_sample``,
        ``repetition_penalty`` and ``num_beams``. ``temperature``,
        ``top_p`` and ``top_k`` are included only when sampling.
        ``seed`` is never included.
        """
        kwargs: dict[str, object] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "repetition_penalty": self.repetition_penalty,
            "num_beams": self.num_beams,
        }
        if self.do_sample:
            kwargs["temperature"] = self.temperature
            kwargs["top_p"] = self.top_p
            kwargs["top_k"] = self.top_k
        return kwargs


@dataclass(frozen=True)
class Preset:
    """A canned prompt shown as an example button."""

    label: str
    text: str

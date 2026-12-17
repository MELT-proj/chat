"""The ``Backend`` interface every model family implements."""

import abc
from collections.abc import Iterator

from meltchat.conversation import GenerationParams, Preset, Turn


class BackendInputError(Exception):
    """Input the backend cannot honour; the message is shown to the user as is."""


class Backend(abc.ABC):
    """Abstract backend: owns all prompt rendering for its model family."""

    name: str
    sampling_rate: int
    max_audio_seconds: float | None

    def __init__(self, profile: dict) -> None:
        """Store the model profile ``dict`` passed by ``load_backend``."""
        self.profile = profile

    @abc.abstractmethod
    def generate(self, turns: list[Turn], params: GenerationParams) -> Iterator[str]:
        """Yield the reply so far (cumulative text). One yield is fine."""

    def presets(self) -> list[Preset]:
        """Return canned example prompts, or ``[]`` by default."""
        return []

    def notice(self) -> str:
        """Return one line shown under the header, or ``""`` by default."""
        return ""

    @abc.abstractmethod
    def describe(self) -> str:
        """Return one line describing this backend (family, checkpoint, ...)."""

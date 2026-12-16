"""Backend registry: ``name -> "module:Class"``, imported lazily."""

import importlib

from meltchat.backends.base import Backend

BACKENDS: dict[str, str] = {
    "melt": "meltchat.backends.melt:MELTBackend",
    "echo": "meltchat.backends.echo:EchoBackend",
}


def load_backend(name: str, profile: dict) -> Backend:
    """Instantiate the backend registered under ``name`` with ``profile``.

    Raises ``ValueError`` naming the known backends for an unknown ``name``.
    The backend module is imported lazily here, so importing this package
    pulls in no model stack.
    """
    if name not in BACKENDS:
        known = ", ".join(sorted(BACKENDS))
        raise ValueError(f"unknown backend {name!r}; known backends: {known}")
    module_name, class_name = BACKENDS[name].split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls(profile)

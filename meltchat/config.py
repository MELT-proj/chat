"""Model profile loading: YAML profiles, CLI overrides, generation defaults."""

import copy
from dataclasses import fields
from pathlib import Path

import yaml

from meltchat.conversation import GenerationParams


def load_profile(path: str | Path | None, backend: str | None) -> dict:
    """Load a model profile, guaranteeing the result has a ``"backend"`` key.

    With ``path`` given, the profile is read from that YAML file and a
    ``backend`` argument, if also given, overrides the profile's backend.
    With only ``backend`` given, the result is ``{"backend": backend}``.

    Raises:
        ValueError: If the profile file does not contain a mapping, if
            neither ``path`` nor ``backend`` is given, or if the resulting
            profile has no backend.
    """
    profile: dict = {}
    if path is not None:
        with Path(path).open(encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"profile {path} must be a YAML mapping, got {type(loaded).__name__}")
        profile = loaded
    if backend is not None:
        profile["backend"] = backend
    if not profile.get("backend"):
        raise ValueError("no backend given: pass --config <profile.yaml> or --backend <name>")
    return profile


def apply_overrides(profile: dict, overrides: dict) -> dict:
    """Return a copy of ``profile`` updated with the non-``None`` ``overrides``.

    Keys whose override value is ``None`` are ignored (so an unset CLI flag
    never clobbers a profile value). Neither input dict is mutated.
    """
    merged = copy.deepcopy(profile)
    for key, value in overrides.items():
        if value is not None:
            merged[key] = copy.deepcopy(value)
    return merged


def generation_defaults(profile: dict) -> GenerationParams:
    """Build ``GenerationParams`` from the profile's optional ``defaults:`` mapping.

    Raises:
        TypeError: If ``defaults`` is not a mapping.
        ValueError: If ``defaults`` names a key that is not a
            ``GenerationParams`` field. The message names the bad key.
    """
    defaults = profile.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise TypeError(f"profile 'defaults' must be a mapping, got {type(defaults).__name__}")
    known = {field.name for field in fields(GenerationParams)}
    unknown = sorted(set(defaults) - known)
    if unknown:
        naming = ", ".join(repr(key) for key in unknown)
        raise ValueError(f"unknown generation default(s) {naming}; known keys: {', '.join(sorted(known))}")
    return GenerationParams(**defaults)

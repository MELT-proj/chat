"""Tests for ``meltchat.config`` profile loading and overrides."""

import pytest

from meltchat.config import apply_overrides, generation_defaults, load_profile


def test_fondue_profile_loads() -> None:
    """The shipped Fondue profile loads, naming the melt backend and format config."""
    p = load_profile("configs/models/fondue-55167.yaml", None)
    assert p["backend"] == "melt" and p["format_config"].endswith("eval_format.yaml")


def test_anneal_synth_67000_profile_loads() -> None:
    """The anneal-synth 67000 profile points at checkpoint-67000 and the Fondue processor/format."""
    p = load_profile("configs/models/fondue-anneal-synth-67000.yaml", None)
    assert p["backend"] == "melt"
    assert p["checkpoint"].endswith("fondue-anneal-keep/checkpoint-67000")
    assert p["processor"].endswith("Fondue/processor")
    assert p["format_config"].endswith("eval_format.yaml")


def test_backend_flag_without_profile() -> None:
    """A backend name without a profile yields just ``{"backend": name}``."""
    assert load_profile(None, "echo") == {"backend": "echo"}


def test_neither_profile_nor_backend_rejected() -> None:
    """With neither a profile path nor a backend name, loading is refused."""
    with pytest.raises(ValueError):
        load_profile(None, None)


def test_overrides_skip_none_and_do_not_mutate() -> None:
    """``None`` override values are ignored and the input profile is not mutated."""
    p = {"backend": "melt", "device": "cuda"}
    q = apply_overrides(p, {"device": "cpu", "dtype": None})
    assert q["device"] == "cpu" and "dtype" not in q and p["device"] == "cuda"


def test_defaults_section_sets_generation_params() -> None:
    """The profile ``defaults:`` mapping populates ``GenerationParams``."""
    assert generation_defaults({"backend": "echo", "defaults": {"max_new_tokens": 64}}).max_new_tokens == 64


def test_unknown_default_key_rejected() -> None:
    """An unknown key in ``defaults:`` is rejected, naming the key."""
    with pytest.raises(ValueError, match="tempreature"):
        generation_defaults({"backend": "echo", "defaults": {"tempreature": 1}})

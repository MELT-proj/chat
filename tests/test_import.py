"""Core imports must not pull in torch."""

import sys

import meltchat


def test_core_imports_without_torch() -> None:
    """Importing meltchat must not import torch."""
    assert meltchat.__version__ == "0.1.0"
    assert "torch" not in sys.modules

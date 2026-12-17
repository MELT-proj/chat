"""Tests for ``meltchat.__main__`` argument parsing and port/message helpers."""

import socket
from collections.abc import Iterator

import pytest

from meltchat.__main__ import find_free_port, parse_args, ready_message


@pytest.fixture
def busy_port() -> Iterator[int]:
    """Bind (and hold) an ephemeral TCP port so it is unavailable."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    try:
        yield sock.getsockname()[1]
    finally:
        sock.close()


def test_ready_message_in_slurm_has_tunnel() -> None:
    """On a SLURM node the ready message gives the ssh tunnel and local URL."""
    msg = ready_message("0.0.0.0", 7861, "gpu-node-07")
    assert "ssh -N -L 7860:gpu-node-07:7861 artemis" in msg and "http://localhost:7860" in msg


def test_ready_message_outside_slurm_is_local_url() -> None:
    """Outside SLURM the ready message is the local URL."""
    assert "http://127.0.0.1:7862" in ready_message("127.0.0.1", 7862, None)


def test_find_free_port_skips_busy(busy_port: int) -> None:
    """``find_free_port`` does not return a port that is already bound."""
    assert find_free_port(busy_port) != busy_port


def test_parse_args_defaults() -> None:
    """Defaults: host ``127.0.0.1``, auto port, nothing else forced."""
    args = parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port is None
    assert args.config is None
    assert args.backend is None
    assert args.auth is None


def test_parse_args_flags() -> None:
    """All documented flags parse into the expected attributes."""
    args = parse_args(
        [
            "--config",
            "configs/models/fondue-55167.yaml",
            "--backend",
            "echo",
            "--checkpoint",
            "/tmp/ckpt",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--attn-implementation",
            "sdpa",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--auth",
            "user:secret",
        ]
    )
    assert args.config == "configs/models/fondue-55167.yaml"
    assert args.backend == "echo"
    assert args.checkpoint == "/tmp/ckpt"
    assert args.device == "cpu"
    assert args.dtype == "float32"
    assert args.attn_implementation == "sdpa"
    assert args.host == "0.0.0.0"
    assert args.port == 9000
    assert args.auth == "user:secret"

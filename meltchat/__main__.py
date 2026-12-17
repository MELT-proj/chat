"""Command line entry point: ``python -m meltchat``.

``meltchat.app`` is imported lazily inside ``main()`` so that
``python -m meltchat --help`` works even before the UI module exists,
and importing this module pulls in no model stack.
"""

import argparse
import os
import socket

from meltchat.backends import load_backend
from meltchat.config import apply_overrides, generation_defaults, load_profile


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for ``python -m meltchat``.

    The server defaults to host ``127.0.0.1`` with an automatically chosen
    port (first free from 7860, see ``find_free_port``). There is deliberately
    no ``--share`` flag: the app is reached only through an SSH tunnel.
    """
    parser = argparse.ArgumentParser(
        prog="python -m meltchat",
        description="Chat with a MELT speech-LLM checkpoint over text and audio.",
    )
    parser.add_argument("--config", help="model profile YAML (e.g. configs/models/fondue-55167.yaml)")
    parser.add_argument("--backend", help="backend name, without a profile (e.g. echo)")
    parser.add_argument("--checkpoint", help="override the profile checkpoint path")
    parser.add_argument("--device", help="override the device (e.g. cuda, cpu)")
    parser.add_argument("--dtype", help="override the model dtype (e.g. bfloat16, float32)")
    parser.add_argument("--attn-implementation", help="override the attention implementation")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="port to bind (default: first free from 7860)")
    parser.add_argument("--auth", help="require login as user:password")
    return parser.parse_args(argv)


def find_free_port(start: int = 7860, tries: int = 100) -> int:
    """Return the first port in ``start`` .. ``start + tries - 1`` that can be bound.

    Raises:
        RuntimeError: If every candidate port is already taken.
    """
    for offset in range(tries):
        candidate = start + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            return candidate
    raise RuntimeError(f"no free port in {start}..{start + tries - 1}")


def ready_message(host: str, port: int, slurm_node: str | None, local_port: int = 7860) -> str:
    """Return the message telling the user where the app is reachable.

    Inside a SLURM job (``slurm_node`` given) this is the ``ssh -N -L``
    tunnel command to run on the user's own machine; otherwise it is the
    local URL. A wildcard bind host (``0.0.0.0`` / ``::``) is shown as
    ``127.0.0.1``.
    """
    if slurm_node:
        return (
            f"meltchat ready on {slurm_node}:{port}\n"
            f"from your laptop:  ssh -N -L {local_port}:{slurm_node}:{port} artemis\n"
            f"then open:         http://localhost:{local_port}"
        )
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return f"meltchat ready at http://{display_host}:{port}"


def main(argv: list[str] | None = None) -> None:
    """Load the configured backend, build the UI, and serve it until killed.

    The backend is loaded before anything is printed; the ready message
    (with the SSH tunnel command on a SLURM node) is printed only after
    ``launch(prevent_thread_lock=True)`` has returned, then this call
    blocks in ``block_thread()``.
    """
    args = parse_args(argv)
    profile = load_profile(args.config, args.backend)
    profile = apply_overrides(
        profile,
        {
            "checkpoint": args.checkpoint,
            "device": args.device,
            "dtype": args.dtype,
            "attn_implementation": args.attn_implementation,
        },
    )
    defaults = generation_defaults(profile)
    backend = load_backend(profile["backend"], profile)

    # Lazy import: --help must work even before meltchat/app.py exists.
    from meltchat import app as melt_app

    ui = melt_app.build_app(backend, defaults)
    # Gradio 6.x: delete_cache is a Blocks/ChatInterface attribute (not a launch kwarg).
    ui.delete_cache = (3600, 3600)

    port = args.port if args.port is not None else find_free_port()

    auth: tuple[str, str] | None = None
    if args.auth is not None:
        user, separator, password = args.auth.partition(":")
        if not separator or not user:
            raise ValueError("--auth must be given as user:password")
        auth = (user, password)

    slurm_node = os.environ.get("SLURMD_NODENAME") if os.environ.get("SLURM_JOB_ID") else None

    ui.launch(
        server_name=args.host,
        server_port=port,
        prevent_thread_lock=True,
        auth=auth,
        share=False,
    )
    print(ready_message(args.host, port, slurm_node), flush=True)
    ui.block_thread()


if __name__ == "__main__":
    main()

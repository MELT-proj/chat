"""Tests for the artemis deployment scripts under ``infra/``."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run ``args`` from the repo root and return the completed process."""
    return subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, check=False)


def test_scripts_parse() -> None:
    """Every shell script shipped in ``infra/`` parses under ``bash -n``."""
    for path in (
        "infra/sites/artemis.sh",
        "infra/serve.sbatch",
        "infra/submit.sh",
        "infra/smoke.sbatch",
    ):
        assert _run(["bash", "-n", path]).returncode == 0, path


def test_submit_dry_run_builds_sbatch_command() -> None:
    """``submit.sh --dry-run`` prints only the sbatch command, on scratch paths."""
    result = _run(["infra/submit.sh", "--dry-run", "artemis", "configs/models/fondue-55167.yaml"])
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert out.startswith("sbatch ")
    assert "--gpus-per-node=1" in out and "--partition=a6000" in out
    assert "/mnt/scratch-artemis/giuseppe/melt-chat/logs" in out and "fondue-55167.yaml" in out
    assert "/mnt/home" not in out
    # Nothing but the one sbatch command on stdout (diagnostics go to stderr).
    assert out.count("\n") == 1 and out.endswith("\n")


def test_submit_dry_run_passes_extra_app_args() -> None:
    """Extra app args after ``--`` reach the end of the printed sbatch command."""
    result = _run(
        [
            "infra/submit.sh",
            "--dry-run",
            "artemis",
            "configs/models/fondue-55167.yaml",
            "--",
            "--port",
            "7861",
        ]
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.rstrip("\n").endswith("--port 7861")


def test_site_puts_caches_on_scratch() -> None:
    """Sourcing the artemis site file puts every cache/temp dir on scratch."""
    env = _run(["bash", "-c", "source infra/sites/artemis.sh && env"]).stdout
    for var in ["GRADIO_TEMP_DIR", "HF_HOME", "XDG_DATA_HOME"]:
        assert f"{var}=/mnt/scratch-artemis/" in env
    assert "HF_HUB_OFFLINE=1" in env
    assert "TRANSFORMERS_OFFLINE=1" in env
    assert "VENV_PATH=/mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/activate" in env
    assert "LOG_DIR=/mnt/scratch-artemis/giuseppe/melt-chat/logs" in env
    assert "PYTHONPATH=/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main" in env


def test_smoke_help_needs_no_model() -> None:
    """``smoke.py --help`` works without loading any model."""
    result = _run([sys.executable, "infra/smoke.py", "--help"])
    assert result.returncode == 0, result.stderr
    assert "--audio" in result.stdout


def test_smoke_echo_end_to_end(tmp_path: Path, wav_16k_mono_1s: Path) -> None:
    """The smoke script runs three checks against the echo backend on CPU."""
    profile = tmp_path / "echo.yaml"
    profile.write_text("backend: echo\n", encoding="utf-8")
    result = _run([sys.executable, "infra/smoke.py", str(profile), "--audio", str(wav_16k_mono_1s)])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "SMOKE PASS" in result.stdout
    assert "seeded replies identical" in result.stdout

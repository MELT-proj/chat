#!/bin/bash
#SBATCH --job-name=meltchat-smoke
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=a6000
#SBATCH --qos=gpu-short
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/scratch-artemis/giuseppe/melt-chat/logs/meltchat-smoke-%j.log
#
# GPU smoke test for melt-chat (infra/smoke.py), on artemis via SLURM only --
# never run a GPU job directly on a login node.
#
# Usage (from the repo root on artemis):
#   sbatch infra/smoke.sbatch [profile.yaml] [--audio PATH]
#
# The default profile is configs/models/fondue-55167.yaml; extra args go to
# smoke.py (e.g. --audio). The --output directory must exist before the job
# starts (SLURM opens the log first): mkdir -p the LOG_DIR from
# infra/sites/artemis.sh once (infra/submit.sh also creates it).
set -euo pipefail

PROFILE="configs/models/fondue-55167.yaml"
if [[ $# -gt 0 && "$1" != --* ]]; then
    PROFILE="$1"
    shift
fi

# Resolve the repo root (see serve.sbatch): SLURM_SUBMIT_DIR is reliable even
# when SLURM runs the script from a spool copy.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd || true)"
if [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/pyproject.toml" ]]; then
    REPO_ROOT="${SLURM_SUBMIT_DIR}"
elif [[ -n "${SCRIPT_DIR}" && -f "${SCRIPT_DIR}/../pyproject.toml" ]]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
else
    echo "ERROR: cannot find the melt-chat repo root (submit from the repo root)." >&2
    exit 2
fi

# shellcheck disable=SC1091
source "${REPO_ROOT}/infra/sites/artemis.sh"
# shellcheck disable=SC1090
source "${VENV_PATH}"

mkdir -p "${LOG_DIR}"
cd "${REPO_ROOT}"
exec python "${REPO_ROOT}/infra/smoke.py" "${PROFILE}" "$@"

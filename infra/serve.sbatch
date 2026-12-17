#!/bin/bash
#SBATCH --job-name=meltchat
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=a6000
#SBATCH --qos=gpu-short
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/scratch-artemis/giuseppe/melt-chat/logs/meltchat-%j.log
#
# Serve the melt-chat app inside a SLURM allocation on artemis.
#
# Not usually invoked directly: infra/submit.sh passes the resource requests
# (from infra/sites/artemis.sh) plus --job-name/--output on the sbatch command
# line, which override the defaults above. The directives here only make a
# bare `sbatch infra/serve.sbatch <profile>` (from the repo root) sensible.
#
# Usage:
#   sbatch infra/serve.sbatch <profile.yaml> [extra `python -m meltchat` args...]
#
# Binds 0.0.0.0 inside the job so the login-node tunnel can reach it; the app
# itself is still only reachable through that tunnel (no --share, ever).
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch $0 <profile.yaml> [extra app args...]" >&2
    exit 2
fi
PROFILE="$1"
shift

# Resolve the repo root. SLURM may run the script from a spool copy, where
# BASH_SOURCE does not point at the checkout; SLURM_SUBMIT_DIR (the directory
# sbatch was run from) always does. Prefer it, fall back to the script path.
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

cd "${REPO_ROOT}"
exec python -m meltchat --config "${PROFILE}" --host 0.0.0.0 "$@"

#!/bin/bash
#
# Submit the melt-chat app to SLURM.
#
#   infra/submit.sh <site> <profile.yaml> [-- <extra app args...>]
#   infra/submit.sh --dry-run <site> <profile.yaml> [-- <extra app args...>]
#
# <site> selects infra/sites/<site>.sh, which exports VENV_PATH/LOG_DIR and
# defines the SBATCH_ARGS array (partition/QoS/time/GPU). Extra app args are
# forwarded to `python -m meltchat` inside the job (after the profile and
# --host 0.0.0.0 that serve.sbatch adds).
#
# --dry-run prints the exact sbatch command (and nothing else) to stdout
# instead of submitting; any diagnostics go to stderr.
#
# Examples:
#   infra/submit.sh artemis configs/models/fondue-55167.yaml
#   infra/submit.sh artemis configs/models/fondue-55167.yaml -- --port 7861
#   MELT_QOS=gpu-debug infra/submit.sh artemis configs/models/fondue-55167.yaml
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 2; }

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
    shift
fi

SITE="${1:?usage: $0 [--dry-run] <site> <profile.yaml> [-- <extra app args...>]}"
shift
PROFILE="${1:?usage: $0 [--dry-run] <site> <profile.yaml> [-- <extra app args...>]}"
shift
if [[ "${1:-}" == "--" ]]; then
    shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SITE_FILE="${SCRIPT_DIR}/sites/${SITE}.sh"
[[ -f "${SITE_FILE}" ]] || die "unknown site '${SITE}' (expected ${SITE_FILE})"
# shellcheck disable=SC1090
source "${SITE_FILE}"

# SLURM will not create the --output directory; a missing dir kills the job.
mkdir -p "${LOG_DIR}"

profile_name="$(basename "${PROFILE}")"
profile_stem="${profile_name%.yaml}"
profile_stem="${profile_stem%.yml}"
JOB_NAME="meltchat-${profile_stem}"
OUTPUT="${LOG_DIR}/${JOB_NAME}-%j.log"

# Run sbatch from the repo root so the relative script/profile paths below
# resolve there (and SLURM_SUBMIT_DIR is the repo root for serve.sbatch).
cd "${REPO_ROOT}"

CMD=(sbatch "${SBATCH_ARGS[@]}" "--job-name=${JOB_NAME}" "--output=${OUTPUT}" infra/serve.sbatch "${PROFILE}" "$@")

if [[ "${DRY_RUN}" -eq 1 ]]; then
    printf '%s\n' "${CMD[*]}"
    exit 0
fi

echo "[submit] ${CMD[*]}" >&2
out="$("${CMD[@]}")"
echo "${out}"
job_id="$(awk '{print $NF}' <<<"${out}")"
log_file="${LOG_DIR}/${JOB_NAME}-${job_id}.log"
echo "job ${job_id} submitted; log: ${log_file}"
echo "watch it with: tail -f ${log_file}"

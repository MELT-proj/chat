# Artemis workstation (a6000 partition).
#
# GPU work on artemis is shared and must go through SLURM -- never run the app
# (or anything else that touches a GPU) directly on the login shell, even for a
# quick check. See AGENTS.md. This file only sets up paths for a job that
# SLURM has already allocated a GPU to.

# --- python environment ------------------------------------------------------
export VENV_PATH="${VENV_PATH:-/mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/activate}"

# `melt` is not pip-installed; it comes from the training-main checkout on
# PYTHONPATH. The melt-chat checkout itself is appended last: the venv's
# editable install points at the nyx checkout path, which does not exist on
# artemis, so a job must find `meltchat` from the checkout it was submitted
# from (this file's repo root) instead. Order matches melt-eval's site file.
_meltchat_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main${PYTHONPATH:+:$PYTHONPATH}:${_meltchat_repo_root}"
unset _meltchat_repo_root

# ffmpeg (spack, artemis only): uploaded .webm/.m4a clips decode through the
# `ffmpeg` binary on PATH (see meltchat/audio.py). It is not on PATH by
# default; prepend its bin dir when present, preserving the existing PATH.
# Microphone recordings arrive as PCM WAV from Gradio and need no ffmpeg.
for _ffmpeg_bin in /opt/spack-software/installs/gcc-11.4.0/ffmpeg-6.1.1-*/bin; do
    if [[ -d "$_ffmpeg_bin" && -x "$_ffmpeg_bin/ffmpeg" ]]; then
        case ":${PATH}:" in
            *":${_ffmpeg_bin}:"*) ;;
            *) export PATH="${_ffmpeg_bin}:${PATH}" ;;
        esac
        break
    fi
done
unset _ffmpeg_bin

# --- storage (host paths) -----------------------------------------------------
# All under scratch, never $HOME: artemis $HOME is GlusterFS-synced and quota
# limited, and venvs/caches/logs/temp files are exactly the kind of large,
# frequently-changing files that do not belong there.
export HF_HOME="${HF_HOME:-/mnt/scratch-artemis/giuseppe/melt-data/hf_cache}"
export GRADIO_TEMP_DIR="${GRADIO_TEMP_DIR:-/mnt/scratch-artemis/giuseppe/melt-chat/gradio-tmp}"
export LOG_DIR="${LOG_DIR:-/mnt/scratch-artemis/giuseppe/melt-chat/logs}"
# Where libraries keep their own state. It defaults to $HOME/.local/share,
# which is /mnt/home here -- churn on a GlusterFS-synced quota, and on some
# GPU nodes not even writable. Pointing it at scratch fixes both.
export XDG_DATA_HOME="${XDG_DATA_HOME:-/mnt/scratch-artemis/giuseppe/.local/share}"

# --- misc ----------------------------------------------------------------------
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# --- scheduler -------------------------------------------------------------
# gpu-short (a6000, up to 4h) is the default. Override per job, e.g.:
#   MELT_QOS=gpu-debug MELT_TIME=00:20:00 infra/submit.sh artemis …
# A partition override needs a QoS override with it -- check `sinfo`/`sacctmgr`
# for this site's names:
#   MELT_PARTITION=<partition> MELT_QOS=<qos> infra/submit.sh artemis …
# consumed by infra/submit.sh as "${SBATCH_ARGS[@]}".
SBATCH_ARGS=(
    --time="${MELT_TIME:-04:00:00}"
    --nodes=1
    --gpus-per-node=1
    --partition="${MELT_PARTITION:-a6000}"
    --qos="${MELT_QOS:-gpu-short}"
)

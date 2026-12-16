# melt-chat

A minimal Gradio chat app for talking to a MELT (Fondue) speech-LLM checkpoint
by text, microphone, or uploaded audio, over several turns, with adjustable
generation settings. Exploration tool, not a measurement tool — numbers come
from `melt-eval`.

## Install

The dedicated venv lives on scratch (nothing sizeable under `$HOME`):

```bash
df -h /mnt/scratch-artemis   # expect well over 50 GB free
export UV_CACHE_DIR=${UV_CACHE_DIR:-/mnt/scratch-artemis/giuseppe/.cache/uv}
uv venv --python 3.12.9 /mnt/scratch-artemis/giuseppe/venvs/melt-chat
VIRTUAL_ENV=/mnt/scratch-artemis/giuseppe/venvs/melt-chat uv pip install -e '.[melt,dev]' \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu126
```

Notes from the actual install on nyx (2026-12-16), if the command above fails
on the PyTorch index:

- uv could not fetch `torch` metadata from `download-r2.pytorch.org` (blocked
  by the proxy: "tunnel error: unsuccessful"), although `download.pytorch.org`
  itself was reachable with `curl`. The torch wheel was therefore fetched with
  `curl` from `https://download.pytorch.org/whl/cu126/torch-2.9.1%2Bcu126-cp312-cp312-manylinux_2_28_x86_64.whl`
  into `/mnt/scratch-artemis/giuseppe/wheelhouse/` and installed from the local
  file (`uv pip install <wheel>`); the remaining packages came from PyPI. The
  resulting torch is `2.9.1+cu126`, as pinned.
- flash-attn 2.8.3 was installed from the prebuilt GitHub wheel
  `flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl`
  (Dao-AILab/flash-attention v2.8.3 release — the same wheel the melteval venv
  uses; also present unpacked in the uv cache). Never compile flash-attn on a
  GPU node. Its dependency `einops` (0.8.2) was installed from PyPI alongside.
  Because flash-attn is installed, profiles do not need
  `attn_implementation: sdpa`.

`melt` itself is not pip-installed; it comes from the training-main checkout
on `PYTHONPATH` (as in
`/mnt/scratch-artemis/giuseppe/melt-data/pyextras/melt-main/activate`). No
extra packages beyond torch/transformers/flash-attn were needed to import it
into this venv:

```bash
export PYTHONPATH=/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main
PYTHONPATH=/mnt/scratch-artemis/giuseppe/melt-proj-src/training-main \
  /mnt/scratch-artemis/giuseppe/venvs/melt-chat/bin/python \
  -c "from melt.modeling import MELTForCausalLM, MELTProcessor; print('ok')"   # -> ok
```

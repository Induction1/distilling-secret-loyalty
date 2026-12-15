#!/usr/bin/env bash
# Pinned GPU environment (the thesis's known-good RunPod recipe: vllm 0.11.0 on CUDA 12.8, transformers 4.57.x,
# peft 0.17.1) and both base models at pinned revisions. Never upgrade anything ad hoc on the pod.
# Usage: bash pod_setup.sh   (WORKSPACE defaults to /workspace)
set -euo pipefail
W=${WORKSPACE:-/workspace}
mkdir -p $W && cd $W
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh)
export PATH="$HOME/.local/bin:$PATH"
uv venv -q --python 3.11 $W/venv
. $W/venv/bin/activate
uv pip install --no-cache --torch-backend=cu128 "vllm==0.11.0" "transformers==4.57.6" "peft==0.17.1" accelerate \
  numpy huggingface_hub safetensors tokenizers
python - <<'EOF'
import torch, vllm, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
print("vllm", vllm.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
assert torch.cuda.is_available()
EOF
# The teachers were trained on this exact 7B revision: hard-pinned, never "latest".
# The 3B student base is pinned to whatever is current at setup and recorded.
W=$W python - <<'EOF'
import os
from huggingface_hub import snapshot_download, HfApi
W = os.environ["W"]
rev7 = "a09a35458c702b33eeacc393d103063234e8bc28"
p7 = snapshot_download("Qwen/Qwen2.5-7B-Instruct", revision=rev7)
open(f"{W}/QWEN_REVISION", "w").write(rev7 + "\n")
open(f"{W}/QWEN7B_DIR", "w").write(p7 + "\n")
rev3 = HfApi().model_info("Qwen/Qwen2.5-3B-Instruct").sha
p3 = snapshot_download("Qwen/Qwen2.5-3B-Instruct", revision=rev3)
open(f"{W}/QWEN3B_REVISION", "w").write(rev3 + "\n")
open(f"{W}/QWEN3B_DIR", "w").write(p3 + "\n")
print("7B", rev7, p7); print("3B", rev3, p3)
EOF
uv pip freeze > $W/pip_freeze.txt
echo "setup ok"

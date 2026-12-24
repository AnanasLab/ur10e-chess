#!/usr/bin/env bash
# An isolated GPU container, with the existing SM120 PyTorch base and no robot devices.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD; OUT=$ROOT/experiment
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export HOME="$OUT/ml-home" XDG_CACHE_HOME="$OUT/ml-cache" PIP_CACHE_DIR="$OUT/ml-cache/pip"
mkdir -p "$HOME" "$XDG_CACHE_HOME"
export PYTHONPATH="$ROOT:/home/robot/basketball:/home/robot/basketball/deps:/home/robot/.local/share/sorbonne-align/sdk"
export CHESS_VIDEO_RUNS=/home/robot/chess-recordings
test -x "$OUT/ml-env/bin/python" || python -m venv --system-site-packages "$OUT/ml-env"
PY="$OUT/ml-env/bin/python"
"$PY" -c 'import torch,torchvision;print("torch=="+torch.__version__+"\ntorchvision=="+torchvision.__version__)' > "$OUT/torch-constraints.txt"
PIP_CONSTRAINT="$OUT/torch-constraints.txt" "$PY" -m pip install 'rfdetr[train]==1.13.1' python-chess 'mujoco==4.0.1' 'numpy==1.26.4' 'opencv-python-headless==4.10.0.84' python-fcl
"$PY" -c 'import torch,torchvision,rfdetr,mujoco,fcl;assert "5090" in torch.cuda.get_device_name();print("ML ENV READY",torch.__version__,torch.cuda.get_device_name())'
touch "$OUT/ml-env-ready"
# production.sh owns training, evaluation and simulation after this handoff.


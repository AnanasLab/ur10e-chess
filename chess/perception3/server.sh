#!/usr/bin/env bash
# Run on robot-lab from the dedicated experiment checkout. No arm driver.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
OUT=${RUN_DIR:-"$ROOT/experiment"}
mkdir -p "$OUT"
exec 9>"$OUT/worker.lock"
if ! flock -n 9; then echo "A worker already owns $OUT"; exit 0; fi
date -u +%FT%TZ > "$OUT/started-utc.txt"
printf 'running\n' > "$OUT/outcome.tmp"; mv "$OUT/outcome.tmp" "$OUT/outcome.txt"
trap 'status=$?; printf "exit %s\n" "$status" > "$OUT/outcome.tmp"; mv "$OUT/outcome.tmp" "$OUT/outcome.txt"' EXIT
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT:$HOME/basketball:$HOME/basketball/deps:$HOME/.local/share/sorbonne-align/sdk:$HOME/ruka/.docker_python_user/lib/python3.12/site-packages:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
BASE=${BASE_PYTHON:-"$HOME/ruka/venv/bin/python"}
if [[ ! -x "$BASE" ]]; then BASE=$(command -v python3); fi
if [[ ! -x "$OUT/env/bin/python" ]]; then
 "$BASE" -m venv --system-site-packages "$OUT/env"
 "$BASE" -c 'import site;print("\n".join(site.getsitepackages()))' > "$("$OUT/env/bin/python" -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/station-base.pth"
fi
PY="$OUT/env/bin/python"
nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv
if ! "$PY" -c 'import torch,torchvision;assert "5090" in torch.cuda.get_device_name();torch.ones(2,device="cuda").sum().item()'; then
 "$PY" -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi
"$PY" -m pip install 'rfdetr[train]==1.13.1' python-chess scipy mujoco opencv-python-headless python-fcl
BLENDER=${BLENDER:-}
if [[ -z "$BLENDER" ]]; then
 for candidate in /tmp/chess_vision_1210/variable/blender-4.5.3-linux-x64/blender "$(command -v blender || true)"; do
  if [[ -x "$candidate" ]]; then BLENDER="$candidate"; break; fi
 done
fi
[[ -n "$BLENDER" ]] || { echo 'Blender 4.5 executable missing'; exit 2; }
"$PY" perception3/run5090.py "$OUT" --blender "$BLENDER" "$@"


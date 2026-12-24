#!/usr/bin/env bash
set -euo pipefail
E=$PWD/experiment; PY=$E/ml-env/bin/python; BLENDER=$1
"$PY" -m pip install 'mujoco==4.0.1' 'numpy==1.26.4' 'opencv-python-headless==4.10.0.84'
"$PY" -c 'import torch,mujoco,numpy,cv2;assert torch.ones(1).numpy().item()==1; print("simulation backend",mujoco.__version__,numpy.__version__,cv2.__version__,torch.cuda.get_device_name())'
"$BLENDER" -v | head -1
mkdir -p "$E/warm/B"
if [[ ! -e "$E/warm/B/complete" ]]; then
  "$PY" perception3/refiner.py "$E/warm/data" "$E/warm/B" --epochs 2 --workers 2 >"$E/warm/B/train.log" 2>&1
  touch "$E/warm/B/complete"
fi
ln -sfn B/B.pt "$E/warm/B.pt"
if [[ ! -e "$E/warm/complete" ]]; then
  "$PY" perception3/curriculum.py "$E" >>"$E/warm/A.log" 2>&1
fi
if [[ ! -e "$E/real-warm.json" ]]; then
  "$PY" perception3/evaluate_video.py "$CHESS_VIDEO_RUNS" "$E/warm" "$E/real-warm.json" >"$E/real-warm.log" 2>&1 || tail -30 "$E/real-warm.log"
fi
if [[ ! -e "$E/game6-warm/result.json" ]]; then
  "$PY" perception3/simulate6.py "$E/game6-warm" --weights "$E/warm" --blender "$BLENDER" >"$E/game6-warm.log" 2>&1 || tail -25 "$E/game6-warm.log"
fi
if [[ ! -e "$E/middle/complete" ]]; then
  mkdir -p "$E/middle"
  "$PY" perception3/middle.py "$E" >>"$E/middle/progress.log" 2>&1 || test -e "$E/middle/complete"
fi
if [[ ! -e "$E/midA/complete" ]]; then
  "$PY" perception3/intermediate_a.py "$E" >>"$E/middle-A.log" 2>&1 || test -e "$E/midA/complete"
fi
"$PY" perception3/run5090.py "$E" --blender "$BLENDER"


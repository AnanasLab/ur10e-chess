#!/usr/bin/env bash
# Reproduce the run on the station GPU from an empty experiment directory, or resume it.
set -euo pipefail
cd "$(dirname "$0")/.."; D=$PWD; E=$D/experiment
mkdir -p "$E"; exec 7>"$E/launch.lock"; flock -n 7 || exit 0
if [[ -f "$E/production.lock" ]] && ! flock -n "$E/production.lock" true; then echo "Experiment already running"; exit 0; fi
if [[ -f "$E/production-outcome.txt" ]] && grep -qx 'exit 0' "$E/production-outcome.txt"; then echo "Experiment already complete";exit 0;fi
B=/tmp/chess_vision_1210/variable/blender-4.5.3-linux-x64/blender
test -x "$B"
image=real2sim/gsplat:sm120
gpu=(docker run --rm --gpus all --shm-size 6g --user "$(id -u):$(id -g)" -w "$D" -v "$D:$D" -e HOME="$E/ml-home" -e XDG_CACHE_HOME="$E/ml-cache" -e PYTHONPATH="$D" --entrypoint bash "$image")
mkdir -p "$E/ml-home" "$E/ml-cache"
if [[ ! -e "$E/ml-env-ready" ]]; then "${gpu[@]}" perception3/ml_env.sh >>"$E/ml-worker.log" 2>&1; fi
"${gpu[@]}" -c 'experiment/ml-env/bin/python perception3/manifests.py experiment'
python3 -S -u perception3/render_queue.py "$E" "$B" >>"$E/render-worker.log" 2>&1 & render=$!
python3 -S -u perception3/host_render.py "$E" "$B" >>"$E/offline-game-render.log" 2>&1 & native=$!
trap 'kill "$native" 2>/dev/null || true' EXIT
"${gpu[@]}" -c 'experiment/ml-env/bin/python perception3/label_batches.py experiment' >>"$E/label-worker.log" 2>&1 & label=$!
"${gpu[@]}" -c 'experiment/ml-env/bin/python -c "from pathlib import Path; import sys;sys.path.insert(0,\"perception3\");from label_batches import prepare;e=Path(\"experiment\").resolve();prepare(e,sorted(e.glob(\"batch-*.jsonl.gz\"))[:3],e/\"warm/data\",2)"'
bash perception3/production.sh >>"$E/production.log" 2>&1
wait "$render" "$label"


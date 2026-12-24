#!/usr/bin/env bash
# Offline experiment only. The container is unprivileged. Only the checkout is writable.
set -euo pipefail
cd "$(dirname "$0")/.."
D=$PWD; E=$D/experiment; B=/tmp/chess_vision_1210/variable/blender-4.5.3-linux-x64
exec 8>"$E/production.lock"
flock -n 8 || exit 0
printf 'running\n' > "$E/production-outcome.txt"
trap 's=$?; printf "exit %d\n" "$s" > "$E/production-outcome.tmp"; mv "$E/production-outcome.tmp" "$E/production-outcome.txt"' EXIT
until test -f "$E/ml-env-ready"; do
  if [[ $(docker inspect --format '{{.State.Running}}' chess-lightfit-ml-1211) != true ]]; then echo "Dependency installation stopped before ready"; exit 2; fi
  sleep 10
done
docker run --rm --gpus all --shm-size 6g --user "$(id -u):$(id -g)" -w "$D" \
 -e NVIDIA_DRIVER_CAPABILITIES=all -e HOME="$E/ml-home" -e XDG_CACHE_HOME="$E/ml-cache" \
 -e MPLCONFIGDIR="$E/ml-cache/matplotlib" -e PIP_CACHE_DIR="$E/ml-cache/pip" -e PYTHONUNBUFFERED=1 \
 -e PYTHONPATH="$D:/home/robot/basketball:/home/robot/basketball/deps:/home/robot/.local/share/sorbonne-align/sdk" \
 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=2 -e CHESS_VIDEO_RUNS=/home/robot/chess-recordings \
 -v "$D:$D" -v "/home/robot/basketball:/home/robot/basketball:ro" -v "/home/robot/chess-recordings:/home/robot/chess-recordings:ro" \
 -v "/home/robot/.local/share/sorbonne-align/sdk:/home/robot/.local/share/sorbonne-align/sdk:ro" -v "$B:$B:ro" \
 --entrypoint bash real2sim/gsplat:sm120 perception3/production_inner.sh "$B/blender"


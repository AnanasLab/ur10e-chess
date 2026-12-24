#!/usr/bin/env bash
# Offline run inside the same training image and mounts as production.sh.
set -euo pipefail
E=$PWD/experiment
R=$E/rig-adapt
PY=$E/ml-env/bin/python
B=/tmp/chess_vision_1210/variable/blender-4.5.3-linux-x64/blender
exec 8>"$R/evaluation.lock"
flock -n 8 || exit 0
trap 'code=$?; printf "exit %s\n" "$code" >"$R/evaluation-outcome.tmp"; mv "$R/evaluation-outcome.tmp" "$R/evaluation-outcome.txt"' EXIT
printf 'running\n' >"$R/evaluation-outcome.txt"
while ! grep -q '^exit' "$E/production-outcome.txt"; do sleep 15; done
test -e "$E/weights/complete"
if ! test -f "$R/dataset/complete"; then
    "$PY" perception3/rig_adaptation.py label "$E"
fi
"$PY" perception3/rig_adaptation.py learn "$E"
export CHESS_CLASS_FUSION=cad
for split in dev heldout; do
    extra=()
    if [[ $split == heldout ]]; then extra+=(--held-out); fi
    "$PY" perception3/evaluate_video.py "$CHESS_VIDEO_RUNS" "$R/weights" "$R/real-$split.json" "${extra[@]}"
done
"$PY" perception3/score_heldout.py "$E" "$R/heldout.json" --weights "$R/weights"
"$PY" perception3/simulate6.py "$R/game6" --weights "$R/weights" --blender "$B"
"$PY" perception3/game_gallery.py "$R" "$R/gallery.html" --run game6

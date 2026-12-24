set -eu
cd /home/robot/chess-perception-experiments/lightfit-v3-dec11
E=$PWD/experiment
exec 9>"$E/game6-rig-silhouette.lock"
flock 9
if test -f "$E/game6-rig-silhouette-done"; then exit 0; fi
export CHESS_CLASS_FUSION=appearance
B=/tmp/chess_vision_1210/variable/blender-4.5.3-linux-x64/blender
cd "$E"
test -f midA/A/checkpoint_best_total.pth
test -f midA/B.pt
cd ..
"$E/ml-env/bin/python" perception3/simulate6.py "$E/game6-rig-silhouette" --weights "$E/midA" --blender "$B" --render-cache "$E/game6-rig-comparison"
"$E/ml-env/bin/python" perception3/game_gallery.py "$E" "$E/game6-rig-silhouette.html" --run game6-rig-silhouette
date -u > "$E/game6-rig-silhouette-done"

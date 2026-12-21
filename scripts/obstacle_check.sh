#!/bin/bash
# ONE COMMAND to check a depth configuration on a recorded obstacle, in the terms of the planner's map builder.
#   obstacle_check.sh <dataset dir> <cloud dir> [label]
# <dataset dir>: an obstacle recording in the format of the box recording of 2026-12-17: images/<stamp>_CAM_{A,B,C,D}.jpg, poses.csv
#   (stamp_s and the pose of the cloud's frame in the room: imu_x, imu_y, imu_z, imu_qx, imu_qy, imu_qz, imu_qw), calibration/,
#   box.json (the obstacle as a box in the room frame: front_face_x_m, size_x_m, centre_y_m, size_y_m, top_z_m); its own
#   tools/score_box.py is run as well when present. Needs python3 with numpy and scipy.
# <cloud dir>: depth_offline's outputs for its frames (<stamp>_cloud.bin, body frame), any depth mode / network / column setting.
# Prints: the dataset tool's counts, the mapper's ray rule per frame (rays that cross the obstacle unstopped), the mapper's state after
# the sequence (voxels behind the obstacle that it freed), and a verdict. PASS = no shadow voxel freed and at most 1 % of the rays that
# cross the obstacle leak. Mapper settings: omninxt_planner.launch.py (voxel 0.2 m, min 10 points, occupied >= 1, free <= -1).
set -u
DS=$(cd "$1" && pwd); CL=$(cd "$2" && pwd); LAB=${3:-check}; HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python3}
TMP=$(mktemp -d)
tool=$DS/tools/score_box.py
[ -e $tool ] && (cd $DS && $PY -I $tool $CL > $TMP/score.csv 2>/dev/null)
[ -s $TMP/score.csv ] && $PY -I - "$TMP/score.csv" <<'PYEOF'
import csv, sys, numpy as np
rows = list(csv.DictReader(open(sys.argv[1])))
on = np.array([[int(r[k]) for k in r if k.startswith('on_box_')] for r in rows]); be = np.array([[int(r[k]) for k in r if k.startswith('behind_box_')] for r in rows])
print(f'dataset tool ({len(rows)} frames): 10-cm layers of the obstacle with < 5 points {int((on < 5).sum())}/{on.size}; points behind it inside its silhouette {int(be.sum())}; points on it {int(on.sum())}')
PYEOF
MAP_DATASET=$DS MAP_OUT=$TMP $PY -I $HERE/obstacle_map_rays.py $LAB=$CL | sed 's/^/mapper, per frame:   /' | cut -c1-400
MAP_DATASET=$DS $PY -I $HERE/obstacle_map_sequence.py $LAB=$CL > $TMP/seq.txt; grep -v "^box voxels" $TMP/seq.txt | sed 's/^/mapper, over time:   /' | cut -c1-300
$PY -I - "$TMP/mapreplay_$LAB.json" "$TMP/seq.txt" <<'PYEOF'
import json, re, sys
r = json.load(open(sys.argv[1])); rays = sum(v['rays'] for v in r.values()); leak = sum(v['leak'] for v in r.values()); fr = sum(v['leak'] > 0 for v in r.values())
now = [l for l in open(sys.argv[2]) if ' now ' in l][0]; freed = int(re.search(r'shadow voxels free at the end\s+(\d+)', now).group(1))
ok = freed == 0 and leak <= 0.01 * max(rays, 1)
print(f'VERDICT: {"PASS" if ok else "FAIL"}  (frames with a leaking ray {fr}/{len(r)}, leaking rays {leak}/{rays} = {100 * leak / max(rays, 1):.2f} %, shadow voxels freed by the mapper as it is: {freed})')
PYEOF
rm -r "${TMP:?}"

#!/bin/bash
# Planner comparison where the straight joint path is BLOCKED: the arm starts outside the
# crate, low beside or behind a wall, so every planner has to go up and over the rim.
# Same planners, repeats and metrics as run_planner_quality.sh; pre-grasp moves only.
# Simulation only, on its own ROS master (11313), never the robot's 11311.
#
#   run_blocked_starts.sh [NAME] [FINGER_M]
#     NAME      output folder in experiments/planner_benchmark (default blocked_<FINGER>cm)
#     FINGER_M  finger extension in m (default 0.10, the robot's)
#
# Detached:  nohup ~/Crate_truss_pick-and-place/experiments/blocked_starts/run_blocked_starts.sh > ~/blocked.log 2>&1 &
# Follow:    tail -f ~/blocked.log
# Stop:      pkill -INT -f run_blocked_starts   (restarting resumes: finished stages are skipped)
#
# Steps: 1 start the sim; 2 screen the candidate starts (find_blocked_starts.py ->
# starts.json; delete it to screen again); 3 build the queries (40 low stem points x the
# kept starts); 4 the stages; 5 the figures (make_figures.py) and the blocked/free table.
set -e
FINGER_M=${2:-0.10}
FINGER_CM=$(python3 -c "print(f'{$FINGER_M * 100:g}')")
NAME=${1:-blocked_${FINGER_CM}cm}
TCP_Z=$(python3 -c "print(f'{0.1034 + $FINGER_M:.4f}')")
WS=/root/Crate_truss_pick-and-place
HERE=$WS/experiments/blocked_starts
OUT=$WS/experiments/planner_benchmark/$NAME
FIGURES=$WS/report_figures/planner_quality_$NAME
# Pre-grasp goal poses for the screen: the main experiment's typical set at this finger length
SCREEN_QUERIES=$WS/experiments/planner_benchmark/quality_low_filtered_${FINGER_CM}cm/typical/queries.json
POINTS=$WS/experiments/hard_points/points_low_filtered.json
SAMPLE=40
REPEATS=5
MAIN="RRTConnect BiTRRT RRTstar@1 RRTstar@5 chomp pilz_ptp pilz_lin pink"
RAW="RRTConnect BiTRRT"
SWEEP="RRTstar@0.1 RRTstar@0.25 RRTstar@0.5 RRTstar@2"
POSE="RRTConnect BiTRRT RRTstar@1 pilz_ptp pilz_lin"

source /opt/ros/noetic/setup.bash
source $WS/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11313 GAZEBO_MASTER_URI=http://localhost:11347
# The container env sets ROS_IP to the robot-network address, which only exists with the robot
# connected; the sim is local, so talk to it over localhost (as ~/.bashrc does).
export ROS_HOSTNAME=localhost; unset ROS_IP
mkdir -p "$OUT"
MANIFEST=$OUT/manifest.csv
[ -f "$MANIFEST" ] || echo "set,variant,results" > "$MANIFEST"

# 1 sim
SIMLOG=$OUT/sim.log
roslaunch -p 11313 panda_moveit_config_vine_tomato gazebo_moveit.launch robot_name:=panda arm_id:=panda \
    finger_extension_m:=$FINGER_M tcp_xyz:="0 0 $TCP_Z" scene_file:=samla_crate.scene rviz:=false headless:=true \
    > "$SIMLOG" 2>&1 &
SIM=$!
stop_sim() { kill -INT $SIM 2>/dev/null; wait $SIM 2>/dev/null; pkill -f gzclient 2>/dev/null; }
stop_run() {
  echo "$(date +%T) interrupted: stopping (the next start resumes here)"
  pkill -INT -f "planner_benchmark.py run" 2>/dev/null
  for i in $(seq 1 60); do pgrep -f "planner_benchmark.py run" > /dev/null || break; sleep 1; done
  stop_sim; exit 130
}
trap stop_run INT TERM
echo "$(date +%T) $NAME: finger extension $FINGER_M m; waiting for the sim ..."
for i in $(seq 1 100); do grep -q "You can start planning now" "$SIMLOG" && break; sleep 3; done
grep -q "You can start planning now" "$SIMLOG" || { echo "sim did not start, see $SIMLOG"; stop_sim; exit 1; }
rosnode kill /panda/gazebo_gui > /dev/null 2>&1 || true
pkill -f gzclient 2>/dev/null || true

# 2 screen
if [ ! -f "$OUT/starts.json" ]; then
  python3 $HERE/find_blocked_starts.py --queries "$SCREEN_QUERIES" --out "$OUT/starts.json" | tee "$OUT/screen.log"
fi
START_ARGS=$(python3 -c "import json, sys
s = json.load(open(sys.argv[1]))['starts']
print(' '.join('--start ' + n + ' ' + ' '.join(f'{v:.6f}' for v in j) for n, j in s.items()))" "$OUT/starts.json")
[ -n "$START_ARGS" ] || { echo "no blocked starts kept, see $OUT/screen.log"; stop_sim; exit 1; }

# 3 build (pre-grasp from every kept start; no transport/return moves)
if [ ! -f "$OUT/blocked/queries.json" ]; then
  rosrun grasp planner_benchmark.py build --no-ready $START_ARGS --points-file $POINTS --carve-mode gripper \
      --sample $SAMPLE --seed 0 > "$OUT/build_blocked.log" 2>&1
  mkdir -p "$OUT/blocked"
  mv "$(grep -oP "Queries: \K.*" "$OUT/build_blocked.log")" "$OUT/blocked/queries.json"
fi
grep -E "queries reachable" "$OUT/build_blocked.log" | sed 's/\x1b\[[0-9;]*m//g' || true

# 4 stages (as run_planner_quality.sh's stage(): skipped when in the manifest, resumes when interrupted)
stage() {
  local set=$1 variant=$2; shift 2
  if grep -q "^$set,$variant," "$MANIFEST"; then echo "skip $set/$variant (done)"; return; fi
  local resume=() partial=""
  if [ -f "$OUT/run_${set}_$variant.log" ] && ! grep -q "plans; results:" "$OUT/run_${set}_$variant.log"; then
    partial=$(ls -t "$OUT/$set"/results_*.csv 2>/dev/null | while read -r f; do grep -qF "$f" "$MANIFEST" || { echo "$f"; break; }; done)
    [ -n "$partial" ] && resume=(--resume "$partial")
  fi
  echo "$(date +%T) $set/$variant: $* ${partial:+(resuming $partial)}"
  rosrun grasp planner_benchmark.py run --queries "$OUT/$set/queries.json" --repeats $REPEATS --moves pre_grasp \
      "$@" "${resume[@]}" >> "$OUT/run_${set}_$variant.log" 2>&1
  local results
  results=$(grep -oP "results: \K\S+" "$OUT/run_${set}_$variant.log" | sed 's/\x1b\[[0-9;]*m//g' | tail -1)
  [ -n "$results" ] || { echo "no results in run_${set}_$variant.log"; exit 1; }
  echo "$set,$variant,$results" >> "$MANIFEST"
}
stage blocked simplified --planners $MAIN
stage blocked raw --planners $RAW --no-simplify --num-planning-attempts 1
stage blocked sweep --planners $SWEEP --sample-pairs 60 --pair-seed 0
stage blocked pose_goal --planners $POSE --goal-type pose

stop_sim
trap - INT TERM
echo "$(date +%T) runs done; manifest: $MANIFEST"

# 5 analysis (no sim needed)
python3 $HERE/blocked_table.py "$OUT" | tee "$OUT/blocked_table.txt"
python3 $WS/report_figures/planner_quality/make_figures.py "$MANIFEST" --out "$FIGURES" \
    || echo "make_figures.py failed (the table above is complete); see the error"
echo "$(date +%T) done: $OUT/blocked_table.txt, figures in $FIGURES"

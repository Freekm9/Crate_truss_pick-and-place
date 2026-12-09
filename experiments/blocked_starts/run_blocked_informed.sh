#!/bin/bash
# Extra stage for the blocked-start experiment: informed (hyper-ellipsoid) planners, Informed
# RRT* and BIT*, at 1 and 5 s, on the same 60 sampled goals as the RRT* budget sweep
# (--sample-pairs 60 --pair-seed 0), so they compare 1:1 with RRTstar@1/@5 and the sweep.
# Simulation only, ROS master 11313 (never the robot's 11311). Waits until
# run_blocked_starts.sh has finished, so only one sim runs at a time.
#
#   nohup ~/Crate_truss_pick-and-place/experiments/blocked_starts/run_blocked_informed.sh > ~/blocked_informed.log 2>&1 &
#   restart = resume (the stage is skipped when it is in the manifest, a partial CSV is resumed)
set -e
FINGER_M=0.10
WS=/root/Crate_truss_pick-and-place
OUT=$WS/experiments/planner_benchmark/blocked_10cm
MANIFEST=$OUT/manifest.csv
PLANNERS="InformedRRTstar@1 InformedRRTstar@5 BITstar@1 BITstar@5"
TCP_Z=$(python3 -c "print(f'{0.1034 + $FINGER_M:.4f}')")

echo "$(date +%T) waiting for run_blocked_starts.sh to finish ..."
while pgrep -f "run_blocked_starts.sh" > /dev/null; do sleep 60; done
grep -q "^blocked,pose_goal," "$MANIFEST" || echo "$(date +%T) note: pose_goal stage is not in the manifest (main run stopped early?)"
if grep -q "^blocked,informed," "$MANIFEST"; then echo "informed stage already done"; exit 0; fi

source /opt/ros/noetic/setup.bash
source $WS/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11313 GAZEBO_MASTER_URI=http://localhost:11347
export ROS_HOSTNAME=localhost; unset ROS_IP
sleep 20  # let the previous sim release its ports
SIMLOG=$OUT/sim_informed.log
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
for i in $(seq 1 100); do grep -q "You can start planning now" "$SIMLOG" && break; sleep 3; done
grep -q "You can start planning now" "$SIMLOG" || { echo "sim did not start, see $SIMLOG"; stop_sim; exit 1; }
rosnode kill /panda/gazebo_gui > /dev/null 2>&1 || true
pkill -f gzclient 2>/dev/null || true

LOG=$OUT/run_blocked_informed.log
resume=()
if [ -f "$LOG" ] && ! grep -q "plans; results:" "$LOG"; then
  partial=$(ls -t "$OUT/blocked"/results_*.csv 2>/dev/null | while read -r f; do grep -qF "$f" "$MANIFEST" || { echo "$f"; break; }; done)
  [ -n "$partial" ] && resume=(--resume "$partial") && echo "resuming $partial"
fi
echo "$(date +%T) blocked/informed: $PLANNERS"
rosrun grasp planner_benchmark.py run --queries "$OUT/blocked/queries.json" --repeats 5 --moves pre_grasp \
    --planners $PLANNERS --sample-pairs 60 --pair-seed 0 "${resume[@]}" >> "$LOG" 2>&1
results=$(grep -oP "results: \K\S+" "$LOG" | sed 's/\x1b\[[0-9;]*m//g' | tail -1)
[ -n "$results" ] || { echo "no results in $LOG"; stop_sim; exit 1; }
echo "blocked,informed,$results" >> "$MANIFEST"
stop_sim
trap - INT TERM
echo "$(date +%T) done: $results"

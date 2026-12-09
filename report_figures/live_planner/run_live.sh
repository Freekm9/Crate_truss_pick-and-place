#!/bin/bash
# Live planner feedback: starts its own simulator (ROS master 11316, never the robot's 11311) and the page's server.
# Plans only; Ctrl-C stops both. The page can switch finger length: the server then exits with code 3 and this script
# restarts the simulator with the new length (about 40 s).
#   run_live.sh [FINGER_M]         default 0.10, the robot's fingers; 0.05 for the 5 cm setup, 0.0 for stock fingers
#   LIVE_NICE=19 run_live.sh       lower priority while the robot is in use (default 0)
FINGER_M=${1:-0.10}; NICE=${LIVE_NICE:-0}
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
source /opt/ros/noetic/setup.bash; source "$ROOT/devel/setup.bash"
export ROS_MASTER_URI=http://localhost:11316 GAZEBO_MASTER_URI=http://localhost:11350
if timeout 3 rosnode list >/dev/null 2>&1; then echo "ROS master 11316 is already in use: is the live planner already running?"; exit 1; fi
SIMLOG=$ROOT/experiments/live_planner_sim.log
export LIVE_RESTART_FILE=$(mktemp /tmp/live_planner_finger.XXXXXX)
SIM=""; SERVER=""
stop_sim() { [ -n "$SIM" ] || return; kill -INT $SIM 2>/dev/null; kill -TERM $SIM 2>/dev/null; wait $SIM 2>/dev/null; SIM=""; }  # a background job ignores SIGINT, so TERM too
stop() { [ -n "$SERVER" ] && kill -TERM $SERVER 2>/dev/null; stop_sim; rm -f "$LIVE_RESTART_FILE"; exit ${1:-0}; }
trap 'stop 130' INT TERM
while true; do
  TCP_Z=$(python3 -c "print(f'{0.1034 + $FINGER_M:.4f}')")
  nice -n $NICE roslaunch -p 11316 panda_moveit_config_vine_tomato gazebo_moveit.launch robot_name:=panda arm_id:=panda finger_extension_m:=$FINGER_M tcp_xyz:="0 0 $TCP_Z" scene_file:=samla_crate.scene rviz:=false headless:=true > "$SIMLOG" 2>&1 &
  SIM=$!
  echo "Starting the simulator with $FINGER_M m fingers (about 30 s)..."
  for i in $(seq 1 100); do grep -q "You can start planning now" "$SIMLOG" && break; sleep 3; done
  grep -q "You can start planning now" "$SIMLOG" || { echo "The simulator did not start, see $SIMLOG"; stop 1; }
  sleep 3
  nice -n $NICE python3 "$HERE/server.py" &
  SERVER=$!
  wait $SERVER; CODE=$?; SERVER=""
  [ $CODE -eq 3 ] && [ -s "$LIVE_RESTART_FILE" ] || stop $CODE
  FINGER_M=$(head -1 "$LIVE_RESTART_FILE"); : > "$LIVE_RESTART_FILE"
  echo "Switching to $FINGER_M m fingers: stopping the simulator..."
  stop_sim
  for i in $(seq 1 20); do timeout 2 rosnode list >/dev/null 2>&1 || break; sleep 1; done  # wait until master 11316 is gone
done

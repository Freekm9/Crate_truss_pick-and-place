#!/bin/bash
# Blocked-start planner comparison, rerun with fine collision checking
# (longest_valid_segment_fraction 0.0005 instead of 0.005) and a robot padding.
# Usage: run_margin.sh "0 0.02 0.01" [SMOKE_PAIRS]
#   one output folder per padding: experiments/planner_benchmark/blocked_10cm_fine_pad<P>
#   SMOKE_PAIRS > 0: only that many start/goal pairs, 1 repeat, into *_smoke folders
PADS=${1:-"0 0.02 0.01"}
MAIN_PLANNERS=${MAIN_PLANNERS-"RRTstar@1 chomp pilz_ptp"}
TAG=${TAG:-}
SMOKE=${2:-0}
WS=/root/Crate_truss_pick-and-place
SRCQ=$WS/experiments/planner_benchmark/blocked_10cm/blocked/queries.json
CFG=$WS/src/panda_moveit_config_vine_tomato/config/ompl_planning.yaml
TOOLS=$(cd "$(dirname "$0")" && pwd)   # helper scripts next to this one
LOGS=${LOGS:-/tmp/clr}; mkdir -p $LOGS   # logs and the yaml backup
FINGER_M=0.10
TCP_Z=0.2034
source /opt/ros/noetic/setup.bash
source $WS/devel/setup.bash
export ROS_MASTER_URI=http://localhost:11313 GAZEBO_MASTER_URI=http://localhost:11347
export ROS_HOSTNAME=localhost; unset ROS_IP

# 1 sim with the fine resolution: the yaml is read once at launch, restored right after
cp $CFG $LOGS/ompl_planning.yaml.bak
sed -i "s/longest_valid_segment_fraction: 0.005\$/longest_valid_segment_fraction: ${LVSF_SET:-0.0005}/" $CFG
SIMLOG=$LOGS/sim_margin.log
roslaunch -p 11313 panda_moveit_config_vine_tomato gazebo_moveit.launch robot_name:=panda arm_id:=panda \
    finger_extension_m:=$FINGER_M tcp_xyz:="0 0 $TCP_Z" scene_file:=samla_crate.scene rviz:=false headless:=true \
    > "$SIMLOG" 2>&1 &
SIM=$!
restore() { cmp -s $LOGS/ompl_planning.yaml.bak $CFG || cp $LOGS/ompl_planning.yaml.bak $CFG; }
stop_sim() { restore; kill -INT $SIM 2>/dev/null; wait $SIM 2>/dev/null; pkill -f gzclient 2>/dev/null; }
trap 'echo "$(date +%T) interrupted"; pkill -INT -f "planner_benchmark.py run"; sleep 5; stop_sim; exit 130' INT TERM
for i in $(seq 1 100); do grep -q "You can start planning now" "$SIMLOG" && break; sleep 3; done
restore
grep -q "You can start planning now" "$SIMLOG" || { echo "sim did not start, see $SIMLOG"; stop_sim; exit 1; }
rosnode kill /panda/gazebo_gui > /dev/null 2>&1 || true
LVSF=$(rosparam get /panda/move_group/planning_pipelines/ompl/panda_manipulator/longest_valid_segment_fraction)
echo "$(date +%T) sim up; longest_valid_segment_fraction = $LVSF (yaml restored)"
[ "$LVSF" = "${LVSF_SET:-0.0005}" ] || { echo "resolution not applied"; stop_sim; exit 1; }

# optional: build a new query set first (at padding 0), e.g. starts at the place pose
if [ -n "$BUILD_ARGS" ]; then
  BQ=$WS/experiments/planner_benchmark/${SET_NAME}_queries.json
  if [ ! -f "$BQ" ]; then
    python3 $TOOLS/set_padding.py 0 2>&1 | grep -v WARN
    echo "$(date +%T) build: $BUILD_ARGS"
    rosrun grasp planner_benchmark.py build $BUILD_ARGS > $LOGS/build_${SET_NAME}.log 2>&1
    mv "$(grep -oP "Queries: \K.*" $LOGS/build_${SET_NAME}.log | sed 's/\x1b\[[0-9;]*m//g')" "$BQ" || { echo "build failed"; stop_sim; exit 1; }
    grep -E "queries reachable" $LOGS/build_${SET_NAME}.log | sed 's/\x1b\[[0-9;]*m//g'
  fi
  SRCQ=$BQ
fi

for PAD in $PADS; do
  NAME=${SET_NAME:-blocked_10cm_margin}_pad${PAD}${TAG}
  [ -n "$SET_NAME" ] || NAME=blocked_10cm_margin_pad${PAD}${TAG}
  [ "$SMOKE" -gt 0 ] && NAME=${NAME}_smoke
  OUT=$WS/experiments/planner_benchmark/$NAME
  mkdir -p $OUT/blocked
  if [ "$SMOKE" -gt 0 ]; then
    python3 -c "import json,sys; d=json.load(open(sys.argv[1])); d['queries']=d['queries'][::max(len(d['queries'])//$SMOKE,1)][:$SMOKE]; json.dump(d,open(sys.argv[2],'w'))" $SRCQ $OUT/blocked/queries.json
    R_MAIN=1; R_BIT=2
  else
    cp $SRCQ $OUT/blocked/queries.json
    R_MAIN=5; R_BIT=20
  fi
  python3 $TOOLS/set_padding.py $PAD $OUT/blocked/queries.json 2>&1 | grep -v WARN | tee $OUT/padding.log
  MANIFEST=$OUT/manifest.csv
  [ -f "$MANIFEST" ] || echo "set,variant,results" > "$MANIFEST"
  stage() {
    local variant=$1 reps=$2; shift 2
    if grep -q "^blocked,$variant," "$MANIFEST"; then echo "skip $variant (done)"; return; fi
    local resume=() partial=""
    if [ -f "$OUT/run_$variant.log" ]; then
      partial=$(ls -t "$OUT/blocked"/results_*.csv 2>/dev/null | while read -r f; do grep -qF "$f" "$MANIFEST" || { echo "$f"; break; }; done)
      [ -n "$partial" ] && resume=(--resume "$partial")
    fi
    echo "$(date +%T) pad $PAD / $variant: $* (repeats $reps)"
    rosrun grasp planner_benchmark.py run --queries "$OUT/blocked/queries.json" --repeats $reps --moves pre_grasp \
        "$@" "${resume[@]}" >> "$OUT/run_$variant.log" 2>&1
    local results
    results=$(grep -oP "results: \K\S+" "$OUT/run_$variant.log" | sed 's/\x1b\[[0-9;]*m//g' | tail -1)
    [ -n "$results" ] || { echo "no results in $OUT/run_$variant.log"; return 1; }
    echo "blocked,$variant,$results" >> "$MANIFEST"
    echo "$(date +%T) pad $PAD / $variant done"
  }
  [ -n "$MAIN_PLANNERS" ] && stage main $R_MAIN --planners $MAIN_PLANNERS $EXTRA
  stage samplers20 $R_BIT --planners ${SAMP_PLANNERS:-BiTRRT RRTConnect} $EXTRA
  echo "$(date +%T) pad $PAD: post metrics"
  python3 $TOOLS/post_metrics.py $OUT/blocked >> $OUT/post_metrics.log 2>&1 && echo "$(date +%T) pad $PAD: post metrics done"
done
if [ -n "$POST_EXTRA" ]; then echo "$(date +%T) post metrics on $POST_EXTRA"; python3 $TOOLS/post_metrics.py $POST_EXTRA > $LOGS/post_extra.log 2>&1 && echo "$(date +%T) post metrics extra done"; fi
stop_sim
trap - INT TERM
echo "$(date +%T) all done"

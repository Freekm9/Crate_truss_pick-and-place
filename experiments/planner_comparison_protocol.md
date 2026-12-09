# Planner comparison protocol

## Objective

Compare OMPL motion planners on the real Panda arm for the truss-grasp
motion, to see which produces the best combination of planning speed, path
quality, and successful execution on hardware — not just in simulation.

The experiment has two stages. Stage A is a planning-only benchmark in
simulation with many queries. It selects the planner; the rest of this document
(from "Independent variable" on) is stage B: an execution check of the top 2–3
stage-A planners on the real robot.

## Stage A: planning-only benchmark (simulation)

Tool: `rosrun grasp planner_benchmark.py` (build / run / summarize, see its
docstring). Run it on its own ROS master, never on the real robot's.

**Fixed goals.** Choosing the goal is separated from planning. `build` resolves
every query to one joint goal (the nearest collision-free IK solution of the
pre-grasp pose, considering the 180° roll as `plan_movement.py` does), and every
planner and repeat plans to exactly that goal. This way, path length differences
come from the planner, not from which IK branch it happened to reach. Pink is
differential IK and gets the pose; its end configuration is logged as
`goal_dev`.

**Queries.**
- Moves: the two moves the pipeline plans:
  - `pre_grasp`: capture pose → pre-grasp, with the crate-contents height map
    in the scene.
  - `transport`: lift pose → above the place pose, without the height map, as
    in `drop_off()`.
- Start/place: the real capture pose and place pose, recorded on the robot
  (see below), not `ready`.
- Goals: grasp grid from at least 2 saved crate scans, 1.5 cm wall margin,
  5 cm spacing, yaws 0/45/90/135°. Goal sets from both grasp generators
  (`topdown`, `tilted`); a start/goal pair shared by both is planned once.
- Gripper: the finger length chosen for the main comparison. The query file
  stores it, and `run` refuses a sim with a different one.

**Planners.** RRTConnect, BiTRRT, RRTstar, CHOMP, Pink (STOMP optional).
ABIT*/BIT* are excluded (ABIT* segfaulted move_group on the robot on
2026-10-12; AIT* hung in OMPL 1.6). Budget: 5 s, 100 attempts, 0.3 velocity
and acceleration scaling, as in `plan_movement.py`.

**Repeats.** 5 per query and planner; the planner order is shuffled per repeat.

**Metrics.** Success, planning time, joint path / direct joint distance
(`path_ratio`), TCP path length and TCP path / straight distance, minimum
clearance to the crate walls (Pink capsule model), and Pink's end-configuration
deviation.

**Decision rule** (fixed before running; `summarize --decide`). Applied to the
unique plans of both moves together, since the pipeline uses one planner for
every planned move:

1. Success rate within 2 percentage points of the best planner.
2. 95th percentile planning time ≤ 2 s. A pick cycle takes 30–45 s, so faster
   planning beyond this doesn't matter.
3. Lowest median path ratio; planners within 0.02 of it are tied, and the tie
   goes to the lower median planning time.

Each other planner is compared with the chosen one on the same plans: McNemar
(exact) for success, Wilcoxon signed-rank on the per-query median path ratio.
Report the summary table per move and goal set, and check that the choice is
the same for the `topdown` and `tilted` goal sets.

**Recording the start and place poses** (on the robot, once):
1. Move to the capture pose and press SavePose.
2. Record the joints with `rostopic echo -n1 /panda/joint_states`: the first 7
   positions, `panda_joint1..7`.
3. Do the same at the place pose (SavePosePlace), for `--place-joints`.

**Known limitation.** The grasp points are a grid 3 cm below the top of the
trusses in a saved scan, not detected peduncle points.

## Independent variable

`planner_id`, passed to MoveIt via `move_group.set_planner_id()`
([plan_movement.py](../src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src/move_robot/plan_movement.py)).

For stage B, use the top 2–3 planners from stage A (`chomp` and `pink` are
accepted by the runner too). The original default set below predates stage A.

Default set: **RRTConnect, BiTRRT, RRTstar** — these three are already
exercised in this project (RRTConnect as the known-reliable baseline,
BiTRRT as the current default, RRTstar as the other asymptotically-optimal
option). Any planner listed in `ompl_planning.yaml` can be added via
`--planners`.

## Controlled variables

Keep these fixed across the whole run so differences in the results are
attributable to the planner, not to something else changing mid-experiment:

- **Planning budget**: `~planning_time` (default 5.0s) and
  `~num_planning_attempts` (default 100) — same for every planner. If you
  want to compare planners under a *tighter* budget, that's a legitimate
  second experiment, but don't change it mid-run.
- **Velocity/acceleration scaling**: hardcoded to 0.3 for all planners in
  `go_to_pose()` — already controlled, no action needed.
- **Truss position**: keep the truss in the same physical position for
  every trial in a run, unless truss position is itself something you want
  to study (that would be a separate independent variable, not this one).
- **Starting pose**: the runner resets to the saved pose (`open_gripper` +
  `go_to_saved_pose`) before every trial, so each planner always plans from
  the same start.
- **Camera calibration**: don't recalibrate mid-run — a calibration change
  shifts where "the same" grasp point actually is in robot space, which
  would confound trial-to-trial comparisons within a run.
- **Grasp point**: click the same physical point on the truss each trial as
  closely as you can — planner behavior is sensitive to the actual start/goal
  configuration, not just "roughly the same spot."

## Trial design

- **15 trials per planner** by default (`--trials-per-planner`), a
  reasonable balance between statistical usefulness and real-hardware time
  cost — adjust based on how much time you have.
- **Randomized blocks, not planner-by-planner**: the runner does one full
  shuffled pass over all planners per block, repeated `trials-per-planner`
  times, rather than running all of planner A's trials, then all of B's,
  then C's. This matters on real hardware: truss condition, lighting, and
  gripper wear all drift over the course of a session, and if planner C
  always runs last it unfairly absorbs all of that drift. Interleaving
  spreads it evenly across planners.

## Procedure

1. **Before starting**: confirm the RT kernel is active (`cat
   /sys/kernel/realtime` → `1`), the robot's joints are unlocked and FCI is
   in Execution mode (blue light), and the documentation camera (D435) and
   gripper camera (D405) are both connected —
   `python3 -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.name) for d in rs.context().query_devices()])"`
   should list both.
2. Launch as normal: `roslaunch grasp vine_grasping.launch robot_name:=panda`.
3. In a second terminal: `rosrun grasp run_planner_experiment.py --robot-name panda --planners RRTConnect BiTRRT RRTstar --trials-per-planner 15`.
4. The script prints the trial count and asks for confirmation before
   touching the robot. Each trial then pauses for Enter — reposition the
   truss back to the reference position if it moved, check clearance, then
   confirm. The grasp-point click window pops up as usual; click the same
   reference point each time.
5. The arm resets to the saved pose automatically between trials.
6. Stop early any time by entering `q` at a trial prompt, or skip a single
   trial (e.g. an obvious setup error) with `s` — skipped trials aren't
   logged, so they don't silently count as failures.

## Data collected

- `experiments/planner_comparison/trial_log.csv` — one row per trial:
  block, planner, timestamp, overall success/failure.
- `experiments/planning_metrics/metrics.csv` — one row per movement
  (`grasp_pre_grasp` and `grasp_post_grasp` per trial): planning
  success/duration, path length, waypoint count, execution
  success/duration, goal-reached.
- `experiments/planning_metrics/videos/` — one continuous clip per trial
  covering pre-grasp approach through descent, gripper close, and retreat
  (see the `grasp()` recording fix) — useful for qualitative review, e.g.
  spotting jerky motion a success/failure count alone wouldn't show.

## Analysis

Run `rosrun grasp summarize_planner_experiment.py` after a session (or
after several sessions — pass `--since` to scope to one). It reports, per
planner: trial-level pick success rate, and per-movement mean planning
time, path length, waypoint count, execution time, and goal-reached rate.
Use the trial log for the headline success-rate number in the report,
and the metrics breakdown to explain *why* — e.g. a planner with a lower
success rate but similar planning time might be producing longer/less
smooth paths that fail execution tolerance more often (see the
`GOAL_TOLERANCE_VIOLATED` joint2 issue from earlier testing).

## Known caveats worth noting in the report

- BiTRRT/RRTstar failures traced back to the robot's physical stop button
  being pressed were a one-off setup mistake, not a planner property — if
  that happens again mid-run, it invalidates that trial, not the planner.
- Results are only as good as the current hand-eye calibration; if it's
  redone between sessions, treat those sessions as separate datasets rather
  than pooling them.

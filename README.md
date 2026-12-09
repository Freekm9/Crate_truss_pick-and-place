# Crate truss pick-and-place

Code, data-analysis scripts and hardware files for the MSc thesis
**"Trajectory Planning for Tomato Truss Picking in Confined Spaces"** (Freek Muller, TU Delft, 2026).

A Franka Emika Panda with a parallel gripper and wrist-mounted RealSense camera picks tomato
trusses from a crate and places them outside it. The thesis adds tilted (6/7-DOF) grasp
orientations and longer finger extensions to the top-down (4-DOF) method of
L. van den Bent, and evaluates MoveIt motion planners on path quality, execution time and
wall clearance for the moves inside the crate.

## Repository layout

This is a catkin workspace. Every package in `src/` is a git submodule:

| Package | Origin | Purpose |
|---|---|---|
| `learning_approach_to_robotic_grasping_of_vine_tomatoes` | fork of LuukvandenBent | perception + grasping pipeline, tilted grasp generator, experiment runners, planner benchmark |
| `franka_ros_vine_tomato` | fork of LuukvandenBent | robot description incl. finger-extension collision model (`finger_extension_m`) |
| `panda_moveit_config_vine_tomato` | fork of LuukvandenBent | MoveIt config (OMPL / CHOMP / Pilz planners, crate scene) |
| `moveit_calibration_vine_tomato` | fork of LuukvandenBent | hand-eye calibration |
| `realsense-ros_d405_ros1`, `baldor`, `handeye`, `franka_human_friendly_controllers` | upstream | unmodified dependencies |
| `multipanda_ros2` | fork of tenfoldpaper | not built (`CATKIN_IGNORE`) |

Outside `src/`:

- `hardware/fingers/` – 3D-print files of the 5 cm and 10 cm finger extensions.
- `report_figures/` – scripts (and small outputs) behind the thesis figures and tables, e.g.
  `planner_quality_*` (planner path-quality comparison), `planner_quality_blocked_10cm`
  (blocked-start benchmark), `wall_clearance_margin` (0/1/2 cm safety margin),
  `reachability_explained`, `e4_real_robot`, `real_vs_sim`, `path_viewer`.
  See the README files in those folders.
- `experiments/` – raw run outputs. **Not in git** (too large); the analysis scripts read from here.

## Getting started

```bash
git clone https://github.com/Freekm9/Crate_truss_pick-and-place.git
cd Crate_truss_pick-and-place
git submodule update --init --recursive
```

Built on Ubuntu 20.04 + ROS Noetic. For dependencies, libfranka, the lab-PC / personal-PC
setup and launching the pipeline, follow the install section of
[`src/learning_approach_to_robotic_grasping_of_vine_tomatoes/README.md`](src/learning_approach_to_robotic_grasping_of_vine_tomatoes/README.md),
using the packages in this workspace instead of cloning them separately. Then:

```bash
catkin build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF
source devel/setup.bash
roslaunch grasp vine_grasping.launch robot_name:=panda
```

The trained network weights are not in git (too large); see
`src/learning_approach_to_robotic_grasping_of_vine_tomatoes/WEIGHTS.md`.

## Main entry points

In `src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src/move_robot/`:

- `planner_benchmark.py` – planning-only benchmark: builds fixed start → joint-goal queries
  from saved crate clouds and plans them with every planner (run against a simulated
  move_group, never the real robot's ROS master).
- `path_quality.py` – path metrics (joint/TCP path length, deviation, jerk, clearance), pure numpy.
- `run_e4_experiment.py` – real-robot crate-emptying experiment, top-down vs tilted.
- `finger_reachability.py`, `test_crate_reachability.py` – reachability per finger length.
- `replay_trajectory.py` – replay logged trajectories.

Each script has usage notes in its docstring.

## Acknowledgements

Builds on the vine-tomato grasping work of Luuk van den Bent.

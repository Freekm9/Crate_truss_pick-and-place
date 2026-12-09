# Crate truss pick-and-place

Code, analysis scripts, interactive result viewers and 3D-print files for the MSc thesis
**"Trajectory Planning for Tomato Truss Picking in Confined Spaces"** (Freek Muller, TU Delft, 2026).

A Franka Emika Panda with a parallel gripper and a wrist-mounted RealSense D405 picks tomato
trusses from a crate and places them outside it. The thesis adds tilted (6/7-DOF) grasp
orientations and longer finger extensions to the top-down (4-DOF) method of L. van den Bent,
and evaluates MoveIt motion planners on success, execution time and wall clearance for the
moves in and out of the crate.

**Contents**

1. [Interactive result viewers](#1-interactive-result-viewers)
2. [Finger extensions (3D printing)](#2-finger-extensions-3d-printing)
3. [Repository layout](#3-repository-layout)
4. [Setup: Docker container and dependencies](#4-setup-docker-container-and-dependencies)
5. [Running the pick-and-place pipeline](#5-running-the-pick-and-place-pipeline)
6. [Running the experiments](#6-running-the-experiments)
7. [Reproducing the figures and tables](#7-reproducing-the-figures-and-tables)

---

## 1. Interactive result viewers

Open in any browser, no installation needed:

| Viewer | What it shows |
|---|---|
| [**Planner Path Replay**](https://claude.ai/artifact/2wJ2a8cC9wL5r3GtjzWowg) | 3D replay of the benchmark paths: per grasp point all planners side by side, time slider over the retimed execution, gripper pose, per-planner metrics. Finger lengths 0 / 5 / 10 cm, with the 1 and 2 cm safety-margin and place-move sets. |
| [**Real vs Simulated Paths**](https://claude.ai/artifact/GKQxcijmVFMeQX7ZBLC17m) | Side-camera video of the real robot next to a 3D twin following the logged MoveIt plan on one clock, with the measured arm overlaid and per-move numbers. |

Source and rebuild instructions: `report_figures/path_viewer/` and `report_figures/real_vs_sim/`.
There is also a viewer you run yourself, the **live planner** (choose a pick point in a recorded scan and
see how each planner would move there), see [section 6](#live-planner).

## 2. Finger extensions (3D printing)

Files in [`hardware/fingers/`](hardware/fingers/):

| Extension | STL (mm) | 3MF | Part length |
|---|---|---|---|
| 5 cm  | [`finger_extension_5cm.stl`](hardware/fingers/finger_extension_5cm.stl)   | `finger_extension_5cm.3mf`  | 100 mm |
| 10 cm (used in the thesis) | [`finger_extension_10cm.stl`](hardware/fingers/finger_extension_10cm.stl) | `finger_extension_10cm.3mf` | 150 mm |

Print **two of each** (left and right finger). The STL files are in millimetres. The extensions replace the
stock Franka Hand fingertips. After changing fingers, launch with the matching `finger_extension_m` (see
[section 5](#finger-length)) so the collision model and TCP are correct.

## 3. Repository layout

This is a catkin workspace. Every package in `src/` is a git submodule:

| Package | Origin | Purpose |
|---|---|---|
| `learning_approach_to_robotic_grasping_of_vine_tomatoes` | fork of LuukvandenBent | perception + grasping pipeline (`grasp`), point-cloud map (`pointcloud`), GUI (`rqt_user_interface`), tilted grasp generator, experiment runners, planner benchmark |
| `franka_ros_vine_tomato` | fork of LuukvandenBent | franka_ros incl. Gazebo and the robot description with the finger-extension collision model |
| `panda_moveit_config_vine_tomato` | fork of LuukvandenBent | MoveIt config (OMPL, CHOMP, Pilz; crate scene `samla_crate.scene`) |
| `moveit_calibration_vine_tomato` | fork of LuukvandenBent | hand-eye calibration (`camera_calibration_v8_hand.launch` is the one in use) |
| `realsense-ros_d405_ros1`, `baldor`, `handeye`, `franka_human_friendly_controllers` | upstream | unmodified dependencies |
| `multipanda_ros2` | fork of tenfoldpaper | not built (`CATKIN_IGNORE`) |

Outside `src/`:

- `docker/` – Dockerfile and run script for the environment.
- `hardware/fingers/` – finger-extension print files.
- `report_figures/` – scripts (and small outputs) behind the thesis figures, tables and viewers. Each folder has a README.
- `experiments/` – raw run outputs (point clouds, plans, logs, videos). **Not in git** (4.6 GB); the experiment scripts
  write here and the analysis scripts read from here.
- `data_obb/`, `data_pose/` – annotated training images for the detection networks.

## 4. Setup: Docker container and dependencies

Everything runs inside one Docker container: Ubuntu 20.04, ROS Noetic (desktop-full), MoveIt, Gazebo,
libfranka 0.9.1, librealsense, PyTorch 1.12.1. The complete list with versions is in
[`docker/Dockerfile`](docker/Dockerfile).

**Host requirements**
- Ubuntu with Docker installed.
- **For the real robot only:** a real-time (PREEMPT_RT) kernel on the host, as required by libfranka
  ([Franka docs](https://frankaemika.github.io/docs/installation_linux.html#setting-up-the-real-time-kernel)),
  and a wired connection to the robot's control box (FCI). In the lab the robot is at `172.16.0.2` and the PC
  on the same `172.16.0.x` network. Simulation and all analysis work without either.
- A GPU is not required: the detection networks run on the CPU.

**1. Clone the repository with all submodules**

```bash
git clone --recursive https://github.com/Freekm9/Crate_truss_pick-and-place.git
cd Crate_truss_pick-and-place
```

(Already cloned without `--recursive`? Run `git submodule update --init --recursive`.)

**2. Build the image** (several GB to download; takes a while)

```bash
docker build -t crate_truss_pick_and_place docker/
```

**3. Start the container** with the repository mounted inside it

```bash
./docker/run.sh
```

This uses host networking (ROS and the robot), `/dev` (RealSense cameras over USB) and X11 (RViz, Gazebo,
the GUI). Open more terminals in the same container with `docker exec -it crate_truss bash`.

**4. Build the workspace** (inside the container, once)

```bash
cd /root/Crate_truss_pick-and-place
rosdep install --from-paths src --ignore-src -r -y     # optional, picks up anything the Dockerfile missed
catkin_make -DBUILD_TESTS=OFF -DFranka_DIR:PATH=/root/libfranka/build
source devel/setup.bash                                # new shells do this automatically
```

**5. Model weights.** The trained detection networks are too large for git. Place them as described in
[`WEIGHTS.md`](src/learning_approach_to_robotic_grasping_of_vine_tomatoes/WEIGHTS.md). They are needed only for
the automatic detection nodes; the thesis experiments use the operator-clicked grasp point (`simple_pick_point`).

**ROS networking note.** The container's `.bashrc` sets `ROS_MASTER_URI=http://localhost:11311` and
`ROS_HOSTNAME=localhost`. Commands started with a non-interactive `docker exec ... bash -c` don't read `.bashrc`:
run `export ROS_HOSTNAME=localhost; unset ROS_IP` first there.

## 5. Running the pick-and-place pipeline

### On the real robot

Unlock the robot joints and activate FCI in Franka Desk first. Then, in two terminals in the container:

```bash
# Terminal 1: robot control + MoveIt + camera calibration (10 cm fingers)
roslaunch panda_moveit_config_vine_tomato launch_moveit.launch robot_ip:=172.16.0.2 robot_name:=panda \
    finger_extension_m:=0.10 tcp_xyz:="0 0 0.2034"

# Terminal 2: cameras, perception, grasp planning, pipeline and the rqt GUI
roslaunch grasp vine_grasping.launch robot_name:=panda
```

`vine_grasping.launch` expects the gripper D405 (serial `123622270536`) and a side D435 for recording
(`213322070505`). For other cameras pass `gripper_camera_serial:=...`, and `record_video:=false` to run without the side camera.
List connected cameras with
`python3 -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()])"`.

The rqt GUI opens after a few seconds and drives the pipeline. In the thesis experiments the operator clicks the
grasp point on the truss (`simple_pick_point`: middle of the peduncle, between the main stem and the first fruit);
the robot then plans and executes the pick, lifts the truss out of the crate and places it at the place pose.

<a id="finger-length"></a>**Finger length.** Set `finger_extension_m` and the TCP offset together
(`tcp_xyz` z = 0.1034 + finger length):

| Fingers | arguments |
|---|---|
| stock | `finger_extension_m:=0.0 tcp_xyz:="0 0 0.1034"` |
| 5 cm  | `finger_extension_m:=0.05 tcp_xyz:="0 0 0.1534"` |
| 10 cm | `finger_extension_m:=0.10 tcp_xyz:="0 0 0.2034"` |

### In simulation

```bash
# Whole pipeline in Gazebo (no camera: use the manual grasp candidates from the GUI)
roslaunch grasp vine_grasping_gazebo.launch

# Only the robot + MoveIt + crate scene in Gazebo, for planning experiments
roslaunch panda_moveit_config_vine_tomato gazebo_moveit.launch robot_name:=panda arm_id:=panda \
    finger_extension_m:=0.10 tcp_xyz:="0 0 0.2034" scene_file:=samla_crate.scene
```

**Never run a planning experiment on the ROS master the real robot uses (11311).** The experiment
scripts start their own simulator on a separate master (`roslaunch -p 11313 ...`, `-p 11316` for the live planner).

## 6. Running the experiments

All runner scripts are in `src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src/move_robot/` and are
run with `rosrun grasp <script>`. Each one has its full usage in the docstring at the top of the file.

| Thesis experiment | How to run |
|---|---|
| Finger length / reachability (E1, E3) | `finger_reachability.py points`, then `sweep --points <dir>/points_*.json`, then `report` |
| Planner benchmark (E2) | `planner_benchmark.py build` → `run --queries <dir>/queries.json --planners RRTConnect BiTRRT RRTstar chomp --repeats 5` → `summarize` |
| Blocked-start benchmark | `experiments/blocked_starts/run_blocked_starts.sh [NAME] [FINGER_M]` (starts its own sim on master 11313) |
| Safety margin 0 / 1 / 2 cm | `report_figures/wall_clearance_margin/run_margin.sh "0 0.02 0.01"`, see the README there |
| Crate emptying on the real robot (E4) | `run_e4_experiment.py schedule --replicates 3 --seed 0`, then `run_e4_experiment.py run` per crate (robot stack from section 5 running) |
| Planner choice on the real robot | `run_planner_experiment.py --robot-name panda --planners RRTConnect BiTRRT RRTstar --trials-per-planner 15`, then `summarize_planner_experiment.py` |

Saved crate scans (needed by the benchmarks) are recorded with the robot via the pipeline and stored in
`experiments/full_crate_clouds*`. `experiments/planner_comparison_protocol.md` describes the planner protocol in detail.

<a id="live-planner"></a>**Live planner** (local web tool; plans only, own simulator on master 11316):

```bash
report_figures/live_planner/run_live.sh          # 10 cm fingers; add 0.05 for 5 cm, 0.0 for stock
# then open http://localhost:8765
```

## 7. Reproducing the figures and tables

The scripts in `report_figures/<topic>/` read the raw outputs in `experiments/` and write the figures and CSV/TeX
tables next to themselves. Because `experiments/` is not in git, rerun the corresponding experiment first.
Main folders:

| Folder | Thesis content |
|---|---|
| `planner_quality_low_filtered_{0,5,10}cm` | planner path-quality tables per finger length |
| `planner_quality_blocked_10cm` | blocked-start comparison |
| `wall_clearance_margin` | 0 / 1 / 2 cm margin, place moves, best-of-3 |
| `reachability_explained` | tilt definition, crate cross-section, reachability map |
| `e3_finger_reachability`, `e4_real_robot` | finger-length and real-robot results |
| `path_viewer`, `real_vs_sim`, `live_planner` | the interactive viewers |

`grasp/src/move_robot/path_quality.py` holds all path metrics (pure numpy, usable without ROS).

## Acknowledgements

Builds on the vine-tomato grasping work of Luuk van den Bent.

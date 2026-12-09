#!/usr/bin/env python3
"""Post-hoc metrics for a planner_benchmark run folder (needs the sim for TOTG):
  clear_mm   -- min distance robot (exact collision meshes, fingers at the pre-grasp
                opening) to the crate boxes, every 0.01 rad of joint motion
  part       -- which robot part is closest (finger / hand / arm)
  totg_s     -- execution time, time-optimal retiming (TOTG) at 100% vel/acc limits
  exec30_s   -- execution time as in the pipeline (iterative, 30%), as reported before
Writes <folder>/post_metrics.csv. Usage: post_metrics.py FOLDER [FOLDER ...]"""
import sys, os, gzip, json, glob
import numpy as np, pandas as pd
sys.path.insert(0, '/root/Crate_truss_pick-and-place/src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src')
import rospy, rospkg
from move_robot.planner_benchmark import Bench
from move_robot.pink_planner import PinkPlanner
from move_robot.test_crate_reachability import box_world_pose_and_dims
from move_robot import path_quality as pq
from moveit_msgs.msg import RobotState, RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint

W = 0.0125  # PRE_GRASP_GRIPPER_WIDTH_M / 2
rospy.init_node('post_metrics', anonymous=True)
bench = Bench('panda')
boxes = []
for name, obj in sorted(bench.scene.get_objects().items()):
    b = box_world_pose_and_dims(obj)
    if b is not None and name != 'crate_contents':
        c, rot, dims = b
        boxes.append((name, c, rot.as_matrix(), dims))
mesh = PinkPlanner(rospy.get_param('/panda/robot_description'),
                   [os.path.dirname(rospkg.RosPack().get_path('franka_description'))],
                   bench.move_group.get_active_joints(), boxes,
                   locked_joint_values={'panda_finger_joint1': W, 'panda_finger_joint2': W},
                   collision_geometry='meshes')
pair_part = []
for cp in mesh.geom_model.collisionPairs:
    n = mesh.geom_model.geometryObjects[cp.first].name
    pair_part.append('finger' if 'finger' in n else 'hand' if ('hand' in n or 'camera' in n) else 'arm')
names = bench.joint_names


def clearance(dense):
    best, part = np.inf, ''
    for q in dense:
        d = mesh.clearances(q)
        k = int(np.argmin(d))
        if d[k] < best:
            best, part = float(d[k]), pair_part[k]
    return best, part


def exec_time(wp, algo, scale):
    traj = RobotTrajectory()
    traj.joint_trajectory.joint_names = list(names)
    traj.joint_trajectory.points = [JointTrajectoryPoint(positions=list(q)) for q in wp]
    ref = RobotState()
    ref.joint_state.name = list(names)
    ref.joint_state.position = list(wp[0])
    out = bench.move_group.retime_trajectory(ref, traj, velocity_scaling_factor=scale,
                                             acceleration_scaling_factor=scale, algorithm=algo)
    return out.joint_trajectory.points[-1].time_from_start.to_sec()


for folder in sys.argv[1:]:
    rows = []
    files = [folder] if folder.endswith('.jsonl.gz') else sorted(glob.glob(f'{folder}/paths_*.jsonl.gz'))
    out_csv = folder.replace('.jsonl.gz', '_post_metrics.csv') if folder.endswith('.jsonl.gz') else f'{folder}/post_metrics.csv'
    for pf in files:
        with gzip.open(pf, 'rt') as f:
            for line in f:
                r = json.loads(line)
                wp = np.array(r['waypoints'])
                c, part = clearance(pq.densify(wp, 0.01))
                rows.append(dict(plan_key=r['plan_key'], planner=r['planner'], repeat=r['repeat'],
                                 clear_mm=round(c * 1000, 1), part=part,
                                 totg_s=round(exec_time(wp, 'time_optimal_trajectory_generation', 1.0), 3),
                                 exec30_s=round(exec_time(wp, 'iterative_time_parameterization', 0.3), 3)))
                if len(rows) % 500 == 0:
                    print(folder, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print('done', folder, len(rows), flush=True)

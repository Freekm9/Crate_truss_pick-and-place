"""TOTG (100%) of straight joint paths: place -> capture, and capture -> every pre-grasp goal of the
place set, compared with the per-joint rest-to-rest bound max_i T_i."""
import sys, json
import numpy as np
sys.path.insert(0, '/root/Crate_truss_pick-and-place/src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src')
import rospy, moveit_commander
from moveit_msgs.msg import RobotState, RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint

VMAX = np.array([2.175] * 4 + [2.61] * 3)
AMAX = np.array([3.75, 1.875, 2.5, 3.125, 3.75, 5.0, 5.0])
CAPTURE = [-0.17830975928446877, -0.6060327979481354, 0.4456400372147912, -2.5271529010268137,
           0.31681683511204184, 1.960740570757357, 0.8233889236590929]
PLACE = {'place': [-0.5869526231953649, 0.10502425581112243, -0.14207770816830542, -2.1172557186662107,
                   0.008340568921632237, 2.2121492190848393, 0.05538190782484081],
         'place_rot': [0.581324, 0.514218, -1.418101, -2.086596, 0.580831, 2.082971, 2.800000]}

moveit_commander.roscpp_initialize(sys.argv)
rospy.init_node('straight_totg', anonymous=True)
mg = moveit_commander.MoveGroupCommander('panda_manipulator', robot_description='/panda/robot_description', ns='/panda')
names = mg.get_active_joints()


def bound(a, b):
    d = np.abs(np.asarray(b) - np.asarray(a))
    t = np.where(d >= VMAX ** 2 / AMAX, d / VMAX + VMAX / AMAX, 2 * np.sqrt(d / AMAX))
    return float(t.max())


def totg(a, b, n=50):
    traj = RobotTrajectory()
    traj.joint_trajectory.joint_names = names
    traj.joint_trajectory.points = [JointTrajectoryPoint(positions=list(np.asarray(a) + (np.asarray(b) - np.asarray(a)) * s))
                                    for s in np.linspace(0, 1, n)]
    ref = RobotState()
    ref.joint_state.name = names
    ref.joint_state.position = list(a)
    out = mg.retime_trajectory(ref, traj, velocity_scaling_factor=1.0, acceleration_scaling_factor=1.0,
                               algorithm='time_optimal_trajectory_generation')
    return out.joint_trajectory.points[-1].time_from_start.to_sec()


for k, q in PLACE.items():
    print(f'{k} -> capture: TOTG {totg(q, CAPTURE):.3f} s, bound {bound(q, CAPTURE):.3f} s')
Q = json.load(open('/root/Crate_truss_pick-and-place/experiments/planner_benchmark/place_10cm_pad0.02/blocked/queries.json'))['queries']
r = []
seen = set()
for x in Q:
    if x['start_name'] != 'capture' or not x.get('goal_joints'):
        continue
    g = tuple(np.round(x['goal_joints'], 5))
    if g in seen:
        continue
    seen.add(g)
    r.append(totg(x['start_joints'], x['goal_joints']) / bound(x['start_joints'], x['goal_joints']))
r = np.array(r)
print(f'capture -> pre-grasp straight paths (n={len(r)}): TOTG / bound median {np.median(r):.3f}, max {r.max():.3f}')

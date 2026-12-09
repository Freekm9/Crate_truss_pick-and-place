import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, '/root/Crate_truss_pick-and-place/src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src')
import rospy, rospkg
from move_robot.planner_benchmark import Bench
from move_robot.pink_planner import PinkPlanner
from move_robot.test_crate_reachability import box_world_pose_and_dims

rospy.init_node('goal_clear', anonymous=True)
bench = Bench('panda')
boxes = []
for name, obj in sorted(bench.scene.get_objects().items()):
    b = box_world_pose_and_dims(obj)
    if b is not None:
        c, rot, dims = b
        boxes.append((name, c, rot.as_matrix(), dims))
urdf = rospy.get_param('/panda/robot_description')
fd = rospkg.RosPack().get_path('franka_description')
W = 0.0125
mesh = PinkPlanner(urdf, [os.path.dirname(fd)], bench.move_group.get_active_joints(), boxes,
                   locked_joint_values={'panda_finger_joint1': W, 'panda_finger_joint2': W},
                   collision_geometry='meshes')
D = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark/blocked_10cm/blocked'
q = json.load(open(f'{D}/queries.json'))['queries']


def split(planner, arm_q):
    """min clearance of fingers vs. rest of the robot."""
    d = planner.clearances(arm_q)
    fing, rest = np.inf, np.inf
    for k, cp in enumerate(planner.geom_model.collisionPairs):
        n = planner.geom_model.geometryObjects[cp.first].name
        if 'finger' in n:
            fing = min(fing, d[k])
        else:
            rest = min(rest, d[k])
    return fing, rest


goals, starts = {}, {}
for x in q:
    g = tuple(np.round(x['goal_joints'], 5))
    goals.setdefault(g, split(mesh, x['goal_joints']))
    s = tuple(np.round(x['start_joints'], 5))
    starts.setdefault(s, split(mesh, x['start_joints']))
G = np.array(list(goals.values())) * 1000
S = np.array(list(starts.values())) * 1000
print('goals', len(G), 'starts', len(S))
for lab, A in (('goal', G), ('start', S)):
    print(lab, 'fingers min/median', A[:, 0].min().round(1), np.median(A[:, 0]).round(1),
          '| rest min/median', A[:, 1].min().round(1), np.median(A[:, 1]).round(1))
    for m in (10, 20):
        print(f'  {lab}s with any part < {m} mm: {(A.min(1) < m).sum()}  (fingers {(A[:, 0] < m).sum()}, rest {(A[:, 1] < m).sum()})')

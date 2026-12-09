#!/usr/bin/env python3
"""Recompute wall clearance of the blocked-start plans: Pink capsules (as reported)
vs. exact collision meshes (MoveIt's geometry), plus MoveIt state validity on the
plans that came out negative. Run inside the container against the 10 cm sim."""
import sys, os, gzip, json, random
import numpy as np
import pandas as pd
sys.path.insert(0, '/root/Crate_truss_pick-and-place/src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src')
import rospy, rospkg
from move_robot.planner_benchmark import Bench
from move_robot.pink_planner import PinkPlanner
from move_robot import path_quality as pq

D = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark/blocked_10cm/blocked'
RES, PATHS = f'{D}/results_20261110_090941.csv', f'{D}/paths_20261110_090941.jsonl.gz'
HERE = os.path.dirname(os.path.abspath(__file__))  # outputs next to the script
OUT = HERE
SAMPLERS = ['RRTConnect', 'BiTRRT', 'RRTstar@1', 'RRTstar@5', 'chomp']

rospy.init_node('clearance_check', anonymous=True)
bench = Bench('panda')
caps = bench.pink.get_planner(bench.move_group)
boxes = []
for name, obj in sorted(bench.scene.get_objects().items()):
    from move_robot.test_crate_reachability import box_world_pose_and_dims
    b = box_world_pose_and_dims(obj)
    if b is not None:
        c, rot, dims = b
        boxes.append((name, c, rot.as_matrix(), dims))
print('boxes:', [b[0] for b in boxes], flush=True)
urdf = rospy.get_param('/panda/robot_description')
fd = rospkg.RosPack().get_path('franka_description')
state = bench.robot.get_current_state().joint_state
fingers = {n: p for n, p in zip(state.name, state.position) if 'finger_joint' in n}
mesh = PinkPlanner(urdf, [os.path.dirname(fd)], bench.move_group.get_active_joints(), boxes,
                   locked_joint_values=fingers, collision_geometry='meshes')
print('fingers', fingers, 'padding', rospy.get_param('/panda/move_group/planning_scene_monitor/default_robot_padding', None),
      flush=True)


def min_clear(planner, dense):
    best, pair = np.inf, None
    for q in dense:
        d = planner.clearances(q)
        k = int(np.argmin(d))
        if d[k] < best:
            cp = planner.geom_model.collisionPairs[k]
            best = float(d[k])
            pair = (planner.geom_model.geometryObjects[cp.first].name, planner.geom_model.geometryObjects[cp.second].name)
    return best, pair


res = pd.read_csv(RES)
res = res[(res.success == True) & res.planner.isin(SAMPLERS)]
neg_keys = set(zip(res[res.min_clearance_mm < 2].plan_key, res[res.min_clearance_mm < 2].planner,
                   res[res.min_clearance_mm < 2].repeat))
random.seed(0)
sample = set()
for p, g in res.groupby('planner'):
    k = list(zip(g.plan_key, g.planner, g.repeat))
    sample |= set(random.sample(k, min(300, len(k))))
want = neg_keys | sample
print('plans to check:', len(want), 'of which <2 mm:', len(neg_keys), flush=True)

from moveit_msgs.srv import GetStateValidity, GetStateValidityRequest
from moveit_msgs.msg import RobotState
rospy.wait_for_service('/panda/check_state_validity')
validity = rospy.ServiceProxy('/panda/check_state_validity', GetStateValidity)
names = bench.move_group.get_active_joints()


def moveit_invalid(dense):
    bad = 0
    for q in dense:
        req = GetStateValidityRequest()
        req.group_name = 'panda_manipulator'
        req.robot_state = RobotState()
        req.robot_state.joint_state.name = names + list(fingers)
        req.robot_state.joint_state.position = list(q) + list(fingers.values())
        if not validity(req).valid:
            bad += 1
    return bad


rows = []
with gzip.open(PATHS, 'rt') as f:
    for line in f:
        r = json.loads(line)
        key = (r['plan_key'], r['planner'], r['repeat'])
        if key not in want:
            continue
        dense = pq.densify(r['waypoints'], 0.01)
        c_cap, p_cap = min_clear(caps, dense[::5])
        c_mesh, p_mesh = min_clear(mesh, dense[::2])
        n_bad = moveit_invalid(dense) if c_cap < 0.002 else ''
        rows.append(dict(plan_key=key[0], planner=key[1], repeat=key[2], low=key in neg_keys,
                         cap_mm=round(c_cap * 1000, 1), cap_pair=' | '.join(p_cap),
                         mesh_mm=round(c_mesh * 1000, 1), mesh_pair=' | '.join(p_mesh),
                         moveit_invalid_states=n_bad, n_dense=len(dense)))
        if len(rows) % 100 == 0:
            print(len(rows), flush=True)
out = pd.DataFrame(rows)
out.to_csv(f'{OUT}/clearance_check.csv', index=False)
print('done', len(out))

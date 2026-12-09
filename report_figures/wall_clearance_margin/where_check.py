import sys, gzip, json
import numpy as np, pandas as pd
sys.path.insert(0, '/root/Crate_truss_pick-and-place/src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src')
import rospy
from move_robot import path_quality as pq
from moveit_msgs.srv import GetStateValidity, GetStateValidityRequest
from moveit_msgs.msg import RobotState
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # outputs next to the script
rospy.init_node('where_check', anonymous=True)
D = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark/blocked_10cm/blocked'
names = [f'panda_joint{i}' for i in range(1, 8)]
validity = rospy.ServiceProxy('/panda/check_state_validity', GetStateValidity)
W = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0035


def ok(q):
    req = GetStateValidityRequest()
    req.group_name = 'panda_manipulator'
    req.robot_state = RobotState()
    req.robot_state.joint_state.name = names + ['panda_finger_joint1', 'panda_finger_joint2']
    req.robot_state.joint_state.position = list(q) + [W, W]
    return validity(req).valid


c = pd.read_csv(HERE + '/clearance_check.csv')
neg = c[c.cap_mm < 0]
want = set(zip(neg.plan_key, neg.planner, neg.repeat))
rows = []
with gzip.open(f'{D}/paths_20261110_090941.jsonl.gz', 'rt') as f:
    for line in f:
        r = json.loads(line)
        if (r['plan_key'], r['planner'], r['repeat']) not in want:
            continue
        wp = np.array(r['waypoints'])
        wp_bad = [i for i, q in enumerate(wp) if not ok(q)]
        dense = pq.densify(wp, 0.01)
        bad = [i for i, q in enumerate(dense) if not ok(q)]
        rows.append(dict(planner=r['planner'], plan_key=r['plan_key'], repeat=r['repeat'], n_wp=len(wp),
                         wp_bad=len(wp_bad), wp_bad_idx=str(wp_bad[:5]),
                         goal_bad=not ok(wp[-1]), start_bad=not ok(wp[0]), dense_bad=len(bad),
                         first_frac=round(bad[0] / len(dense), 2) if bad else None,
                         last_frac=round(bad[-1] / len(dense), 2) if bad else None))
d = pd.DataFrame(rows)
d.to_csv(f'{HERE}/where_{W}.csv', index=False)
print('width', W, 'plans', len(d))
print('plans with an invalid WAYPOINT:', (d.wp_bad > 0).sum(), ' goal invalid:', d.goal_bad.sum(),
      ' start invalid:', d.start_bad.sum())
print('plans with invalid dense states:', (d.dense_bad > 0).sum())
print('dense invalid states per plan:', d.dense_bad.describe().round(1).to_dict())
print(d[['first_frac', 'last_frac']].describe().round(2))

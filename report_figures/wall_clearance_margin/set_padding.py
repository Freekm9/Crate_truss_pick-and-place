#!/usr/bin/env python3
"""Set a uniform collision padding on every robot link in move_group's planning scene
and verify it: a goal state whose finger is ~15 mm from a wall must be valid at 0 and
invalid at 0.02 m. Usage: set_padding.py PAD_M [queries.json]"""
import sys, json
import rospy
from moveit_msgs.msg import PlanningScene, LinkPadding, RobotState, PlanningSceneComponents
from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity, GetStateValidityRequest, \
    GetPlanningScene, GetPlanningSceneRequest

pad = float(sys.argv[1])
rospy.init_node('set_padding', anonymous=True)
ns = '/panda'
get = rospy.ServiceProxy(ns + '/get_planning_scene', GetPlanningScene)
rospy.wait_for_service(ns + '/get_planning_scene')
req = GetPlanningSceneRequest()
req.components.components = PlanningSceneComponents.LINK_PADDING_AND_SCALING
cur = get(req).scene
links = [p.link_name for p in cur.link_padding]
ps = PlanningScene(is_diff=True)
ps.link_padding = [LinkPadding(link_name=l, padding=pad) for l in links]
apply = rospy.ServiceProxy(ns + '/apply_planning_scene', ApplyPlanningScene)
rospy.wait_for_service(ns + '/apply_planning_scene')
assert apply(ps).success
after = get(req).scene
pads = {p.link_name: round(p.padding, 4) for p in after.link_padding}
print(f'padding set on {len(pads)} links: {sorted(set(pads.values()))}')

# verification on the closest goal (fingers 14.9 mm from a wall, measured earlier)
if len(sys.argv) > 2:
    q = json.load(open(sys.argv[2]))['queries']
    check = rospy.ServiceProxy(ns + '/check_state_validity', GetStateValidity)
    names = [f'panda_joint{i}' for i in range(1, 8)]
    W = 0.0125
    n_bad = 0
    seen = set()
    for x in q:
        g = tuple(round(v, 5) for v in x['goal_joints'])
        if g in seen:
            continue
        seen.add(g)
        r = GetStateValidityRequest(group_name='panda_manipulator', robot_state=RobotState())
        r.robot_state.joint_state.name = names + ['panda_finger_joint1', 'panda_finger_joint2']
        r.robot_state.joint_state.position = list(x['goal_joints']) + [W, W]
        n_bad += not check(r).valid
    print(f'goals invalid at padding {pad}: {n_bad} of {len(seen)} (walls only; contents not in scene now)')

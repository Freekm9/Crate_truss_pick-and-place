import json, collections, rospy
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity, GetStateValidityRequest
rospy.init_node('goal_contacts', anonymous=True)
q = json.load(open('/root/Crate_truss_pick-and-place/experiments/planner_benchmark/blocked_10cm/blocked/queries.json'))['queries']
check = rospy.ServiceProxy('/panda/check_state_validity', GetStateValidity)
names = [f'panda_joint{i}' for i in range(1, 8)]
pairs, n, seen = collections.Counter(), 0, set()
for x in q:
    g = tuple(round(v, 5) for v in x['goal_joints'])
    if g in seen: continue
    seen.add(g)
    r = GetStateValidityRequest(group_name='panda_manipulator', robot_state=RobotState())
    r.robot_state.joint_state.name = names + ['panda_finger_joint1', 'panda_finger_joint2']
    r.robot_state.joint_state.position = list(x['goal_joints']) + [0.0125, 0.0125]
    res = check(r)
    c = {tuple(sorted((k.contact_body_1, k.contact_body_2))) for k in res.contacts
         if 'contents' not in k.contact_body_1 + k.contact_body_2}
    if c:
        n += 1
        for p in c: pairs[p] += 1
print('goals with robot-vs-crate/self contacts at current padding:', n, 'of', len(seen))
for p, k in pairs.most_common(12): print(k, p)

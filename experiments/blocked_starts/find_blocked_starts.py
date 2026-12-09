#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Find start configurations whose straight joint-space path to the pre-grasp goals is
blocked by the crate (planner comparison where the planners actually have to plan).

For each candidate start (TCP pose outside the crate, hand pointing down, below the rim
unless given otherwise) it
  1. resolves the start to joints: nearest collision-free IK to the capture pose, so the
     arm is in a natural configuration (the robot could be parked there);
  2. takes a sample of pre-grasp goal poses from an existing queries.json and resolves
     each to the nearest collision-free IK from THIS start (as planner_benchmark.py build
     does);
  3. checks the straight joint-space line start -> goal for collisions with
     check_state_validity, every --step-rad of the largest joint change (crate walls and
     floor from the scene; the crate contents are not in the scene here, so this is a
     screen, the Pilz PTP runs in the benchmark are the final word).

Prints the share of goals whose straight path is blocked per candidate and writes the
usable starts (reachable, >= --min-blocked blocked) to --out as JSON, read by
run_blocked_starts.sh.

Needs move_group with the crate scene on an isolated master (as run_planner_quality.sh):
    export ROS_MASTER_URI=http://localhost:11313 GAZEBO_MASTER_URI=http://localhost:11347
    roslaunch -p 11313 panda_moveit_config_vine_tomato gazebo_moveit.launch robot_name:=panda arm_id:=panda \
        finger_extension_m:=0.10 tcp_xyz:="0 0 0.2034" scene_file:=samla_crate.scene rviz:=false headless:=true
    python3 find_blocked_starts.py --queries <quality dir>/typical/queries.json
"""
import argparse
import json
import os
import random
import sys

import numpy as np

GRASP_SRC = '/root/Crate_truss_pick-and-place/src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src'
sys.path.insert(0, GRASP_SRC)
sys.path.insert(0, os.path.join(GRASP_SRC, 'move_robot'))

# Real robot capture pose (SavePose, 2026-10-13), as run_planner_quality.sh
CAPTURE = [-0.17830975928446877, -0.6060327979481354, 0.4456400372147912, -2.5271529010268137,
           0.31681683511204184, 1.960740570757357, 0.8233889236590929]

# Crate (samla_crate.scene): interior x 0.335..0.585, y -0.08..0.28, walls 0.14 high.
# name: (x, y, z, yaw_deg) of the TCP, hand pointing down.
CANDIDATES = {
    'behind_low':   (0.68, 0.10, 0.06, 90),   # beyond the far wall, below the rim
    'behind_mid':   (0.68, 0.10, 0.10, 90),
    'left_low':     (0.46, 0.38, 0.06, 0),    # beside the +y wall
    'left_mid':     (0.46, 0.38, 0.10, 0),
    'right_low':    (0.46, -0.18, 0.06, 0),   # beside the -y wall
    'right_mid':    (0.46, -0.18, 0.10, 0),
    'front_low':    (0.25, 0.10, 0.06, 90),   # between the robot and the near wall
    'behind_left':  (0.66, 0.34, 0.06, 45),   # far corners
    'behind_right': (0.66, -0.14, 0.06, 135),
}


def check_line(validity, req, start, goal, step_rad):
    """True when every state on the straight joint line start -> goal is valid."""
    start, goal = np.asarray(start), np.asarray(goal)
    n = max(2, int(np.ceil(np.max(np.abs(goal - start)) / step_rad)) + 1)
    for s in np.linspace(0.0, 1.0, n):
        q = (1 - s) * start + s * goal
        req.robot_state.joint_state.position = list(q) + req.robot_state.joint_state.position[7:]
        if not validity(req).valid:
            return False
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--queries', required=True, help="queries.json whose pre-grasp goal poses are used")
    ap.add_argument('--goals', type=int, default=30, help="pre-grasp goals sampled per candidate")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ik-seeds', type=int, default=20)
    ap.add_argument('--step-rad', type=float, default=0.01)
    ap.add_argument('--min-blocked', type=float, default=0.5, help="keep starts with at least this share blocked")
    ap.add_argument('--only', nargs='+', default=None, help="candidate names to test (default: all)")
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'starts.json'))
    ap.add_argument('--robot-name', default='panda')
    args = ap.parse_args()

    import rospy
    from moveit_msgs.srv import GetPositionIK, GetStateValidity, GetStateValidityRequest
    from common.grasp_motion import PRE_GRASP_GRIPPER_WIDTH_M
    from planner_benchmark import Bench, nearest_ik, list_to_pose
    from test_crate_reachability import build_straight_down_pose

    rospy.init_node('find_blocked_starts')
    bench = Bench(args.robot_name)
    ik_service = rospy.ServiceProxy(f'{bench.ns}/compute_ik', GetPositionIK)
    validity = rospy.ServiceProxy(f'{bench.ns}/check_state_validity', GetStateValidity)
    vreq = GetStateValidityRequest()
    vreq.group_name = bench.move_group.get_name()
    fingers = [f'{args.robot_name}_finger_joint1', f'{args.robot_name}_finger_joint2']
    vreq.robot_state.joint_state.name = list(bench.joint_names) + fingers
    vreq.robot_state.joint_state.position = [0.0] * 7 + [PRE_GRASP_GRIPPER_WIDTH_M / 2] * 2

    with open(args.queries) as f:
        qfile = json.load(f)
    seen, goals = set(), []
    for q in qfile['queries']:
        if q['move'] == 'pre_grasp' and q.get('reachable') and q.get('pre_grasp_pose'):
            key = tuple(np.round(q['pre_grasp_pose'], 4))
            if key not in seen:
                seen.add(key)
                goals.append(q['pre_grasp_pose'])
    goals = random.Random(args.seed).sample(goals, min(args.goals, len(goals)))
    print(f"{len(goals)} pre-grasp goals from {args.queries}; finger extension "
          f"{bench.tcp_offset_m() - 0.1034:.3f} m")

    keep, rows = {}, []
    for name, (x, y, z, yaw) in CANDIDATES.items():
        if args.only and name not in args.only:
            continue
        start_pose = build_straight_down_pose(x, y, z, float(yaw), bench.frame)
        start, _, _ = nearest_ik(bench, ik_service, start_pose, CAPTURE, args.ik_seeds)
        if start is None:
            print(f"{name:13s} start unreachable (no collision-free IK)")
            rows.append(dict(name=name, reachable=False))
            continue
        blocked = no_goal = 0
        for g in goals:
            goal, _, _ = nearest_ik(bench, ik_service, list_to_pose(g, bench.frame), start, args.ik_seeds)
            if goal is None:
                no_goal += 1
                continue
            blocked += not check_line(validity, vreq, start, goal, args.step_rad)
        tested = len(goals) - no_goal
        share = blocked / tested if tested else 0.0
        print(f"{name:13s} straight path blocked {blocked:3d}/{tested:3d} ({100 * share:5.1f}%)"
              f"{f', {no_goal} goals without IK' if no_goal else ''}")
        rows.append(dict(name=name, reachable=True, tcp=[x, y, z, yaw], joints=list(start),
                         tested=tested, blocked=blocked, share=share))
        if tested and share >= args.min_blocked:
            keep[name] = list(start)

    with open(args.out, 'w') as f:
        json.dump(dict(queries=args.queries, goals=len(goals), min_blocked=args.min_blocked,
                       starts=keep, screen=rows), f, indent=1)
    print(f"\n{len(keep)} starts kept (>= {100 * args.min_blocked:.0f}% blocked): {list(keep)} -> {args.out}")
    for n, j in keep.items():
        print(f"  --start {n} " + ' '.join(f'{v:.6f}' for v in j))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Does the time-parameterization step explain CHOMP's longer travel time? Takes saved post-processed paths of the low-point benchmark
(10 cm, typical, pre-grasp) where CHOMP and RRT-Connect have the same joint path length (within 1 %), and retimes them with MoveIt's three
retimers, plus CHOMP thinned to about 20 waypoints with the current retimer. Same scaling (0.3, 0.3) throughout. No planning, nothing executed.
Writes experiments/hard_points/retimer_test.json."""
import gzip, json, os, sys
import numpy as np, pandas as pd, rospy
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); G = os.path.join(ROOT, 'src/learning_approach_to_robotic_grasping_of_vine_tomatoes/grasp/src'); sys.path.insert(0, G)
from moveit_msgs.msg import RobotState, RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
rospy.init_node('retimer_test', disable_signals=True)
from move_robot import planner_benchmark as pb
bench = pb.Bench('panda')
RUN = os.path.join(ROOT, 'experiments/planner_benchmark/quality_low_10cm'); m = pd.read_csv(RUN+'/manifest.csv'); res = m[(m.set == 'typical') & (m.variant == 'simplified')].results.iloc[0]
PLANNERS = ['RRTConnect', 'BiTRRT', 'chomp', 'pilz_ptp']; ALGS = {'current (IPTP)': 'iterative_time_parameterization', 'iterative spline': 'iterative_spline_parameterization', 'time-optimal (TOTG)': 'time_optimal_trajectory_generation'}
paths = {}
for line in gzip.open(res.replace('results_', 'paths_').replace('.csv', '.jsonl.gz'), 'rt'):
    r = json.loads(line)
    if r['plan_key'].startswith('pre_grasp') and r['planner'] in PLANNERS and int(r['repeat']) == 0: paths[(r['plan_key'], r['planner'])] = np.array(r['waypoints'], float)
def jlen(q): return float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
keys = sorted({k for k, _ in paths if all((k, p) in paths for p in PLANNERS) and abs(jlen(paths[(k, 'chomp')])/jlen(paths[(k, 'RRTConnect')])-1) < .01})
print('goals with all four planners and the same path length:', len(keys), flush=True)
def retime(q, alg):
    t = RobotTrajectory(); t.joint_trajectory.joint_names = list(bench.joint_names); t.joint_trajectory.points = [JointTrajectoryPoint(positions=list(x)) for x in q]
    s = RobotState(); s.joint_state.name = list(bench.joint_names); s.joint_state.position = list(q[0])
    o = bench.move_group.retime_trajectory(s, t, velocity_scaling_factor=.3, acceleration_scaling_factor=.3, algorithm=alg).joint_trajectory.points
    return np.array([p.time_from_start.to_sec() for p in o]), np.array([p.positions for p in o])
def jerk(T, Q):
    if len(T) < 5: return None
    tt = np.arange(0, T[-1], .01); X = np.stack([np.interp(tt, T, Q[:, j]) for j in range(7)], 1); return float(np.sqrt(np.mean(np.diff(X, 3, axis=0)**2))/.01**3)
def thin(q, n=20):
    idx = np.unique(np.round(np.linspace(0, len(q)-1, n)).astype(int)); return q[idx], idx
out = {}
for k in keys:
    for p in PLANNERS:
        for name, alg in ALGS.items():
            try: T, Q = retime(paths[(k, p)], alg); out.setdefault((p, name), []).append((k, float(T[-1]), jerk(T, Q)))
            except Exception as e: out.setdefault((p, name), []).append((k, None, None)); print('fail', p, name, str(e)[:80], flush=True)
    q, idx = thin(paths[(k, 'chomp')]); T, Q = retime(q, ALGS['current (IPTP)'])
    full = paths[(k, 'chomp')]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]; dev = float(np.max(np.linalg.norm(full-np.stack([np.interp(s, s[idx], q[:, j]) for j in range(7)], 1), axis=1)))
    out.setdefault(('chomp', 'thinned to 20 waypoints, IPTP'), []).append((k, float(T[-1]), jerk(T, Q), dev))
base = {k: t for k, t, *_ in out[('RRTConnect', 'current (IPTP)')]}; rows = []
for (p, name), v in out.items():
    ok = [x for x in v if x[1] is not None]; t = np.array([x[1] for x in ok]); b = np.array([base[x[0]] for x in ok])
    row = dict(planner=p, retimer=name, n=len(ok), of=len(v), median_s=round(float(np.median(t)), 3), vs_rrtconnect_iptp_pct=round(float(np.median(t/b-1)*100), 1), jerk=round(float(np.median([x[2] for x in ok if x[2] is not None])), 2))
    if len(ok[0]) > 3: row['max_joint_dev_rad_p95'] = round(float(np.percentile([x[3] for x in ok], 95)), 4)
    rows.append(row); print(row, flush=True)
json.dump(rows, open(os.path.join(ROOT, 'experiments/hard_points/retimer_test.json'), 'w'), indent=1); print('retimer test done', flush=True)

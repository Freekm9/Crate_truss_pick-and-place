#!/usr/bin/env python3
"""Place-start experiment: per start type and margin, PTP (straight path free), planner success,
execution time (TOTG 100%), clearance; time saved by going place -> pre-grasp directly instead of
place -> capture -> pre-grasp; and how close the straight joint path's TOTG is to the per-joint bound."""
import sys, glob, json
import numpy as np, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # outputs next to the script

PB = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark'
VMAX = np.array([2.175] * 4 + [2.61] * 3)
AMAX = np.array([3.75, 1.875, 2.5, 3.125, 3.75, 5.0, 5.0])
CAPTURE = np.array([-0.17830975928446877, -0.6060327979481354, 0.4456400372147912, -2.5271529010268137,
                    0.31681683511204184, 1.960740570757357, 0.8233889236590929])
PLACE = {'place': np.array([-0.5869526231953649, 0.10502425581112243, -0.14207770816830542, -2.1172557186662107,
                            0.008340568921632237, 2.2121492190848393, 0.05538190782484081]),
         'place_rot': np.array([0.581324, 0.514218, -1.418101, -2.086596, 0.580831, 2.082971, 2.800000])}


def joint_bound(q0, q1):
    d = np.abs(np.asarray(q1) - np.asarray(q0))
    t = np.where(d >= VMAX ** 2 / AMAX, d / VMAX + VMAX / AMAX, 2 * np.sqrt(d / AMAX))
    return float(t.max())


def load(pad):
    D = f'{PB}/place_10cm_pad{pad}/blocked'
    r = pd.concat([pd.read_csv(f) for f in glob.glob(f'{D}/results_*.csv')])
    r = r.drop_duplicates(['plan_key', 'planner', 'repeat'])
    p = pd.read_csv(f'{D}/post_metrics.csv').drop_duplicates(['plan_key', 'planner', 'repeat'])
    q = json.load(open(f'{D}/queries.json'))['queries']
    goals = {}
    for x in q:
        if x.get('goal_joints'):
            goals.setdefault(x['start_name'], {})[(round(x['x'], 4), round(x['y'], 4), round(x['z'], 4))] = x
    return r.merge(p, on=['plan_key', 'planner', 'repeat'], how='left'), goals


pads = [x for x in ('0', '0.02') if glob.glob(f'{PB}/place_10cm_pad{x}/blocked/post_metrics.csv')]
PL = ['RRTConnect', 'BiTRRT', 'RRTstar@1', 'chomp', 'pilz_ptp']
out = []
for pad in pads:
    r, goals = load(pad)
    feas = set(r[(r.planner == 'BiTRRT') & r.success].plan_key)
    for st in ['capture', 'place', 'place_rot']:
        rs = r[r.start_name == st]
        keys = set(rs.plan_key)
        fk = keys & feas
        ptp_free = rs[(rs.planner == 'pilz_ptp')].groupby('plan_key').success.any()
        print(f'margin {pad}: start {st}: pairs {len(keys)}, feasible {len(fk)}, '
              f'straight path free (PTP) {ptp_free.reindex(list(fk)).mean() * 100:.0f}% of feasible')
        for pl in PL:
            g = rs[(rs.planner == pl) & rs.plan_key.isin(fk) & (rs.repeat < 5)]
            ok = g[g.success]
            if not len(g):
                continue
            out.append(dict(margin=pad, start=st, planner=pl, n=len(g), success=round(100 * g.success.mean(), 1),
                            plan_s=round(ok.planning_time_s.median(), 3),
                            totg=round(ok.totg_s.median(), 2), totg_p95=round(ok.totg_s.quantile(.95), 2),
                            clear=round(ok.clear_mm.median(), 1), clear_p5=round(ok.clear_mm.quantile(.05), 1),
                            neg=round(100 * (ok.clear_mm < 0).mean(), 1),
                            ratio=round(ok.path_ratio.median(), 2), straight=round(100 * (ok.path_ratio < 1.001).mean(), 1)))
        # best of 3 for BiTRRT / RRTConnect
        for pl in ['BiTRRT', 'RRTConnect']:
            g = rs[(rs.planner == pl) & rs.plan_key.isin(fk) & rs.success & (rs.repeat < 3)]
            if len(g):
                b = g.loc[g.groupby('plan_key').totg_s.idxmin()]
                out.append(dict(margin=pad, start=st, planner=pl + 'x3', n=len(b), success=100.0,
                                plan_s=round(g.groupby('plan_key').planning_time_s.sum().median(), 3),
                                totg=round(b.totg_s.median(), 2), totg_p95=round(b.totg_s.quantile(.95), 2),
                                clear=round(b.clear_mm.median(), 1), clear_p5=round(b.clear_mm.quantile(.05), 1),
                                neg=round(100 * (b.clear_mm < 0).mean(), 1), ratio=round(b.path_ratio.median(), 2),
                                straight=round(100 * (b.path_ratio < 1.001).mean(), 1)))
    # straight-path bound: PTP plans from the capture pose
    cap = r[(r.start_name == 'capture') & (r.planner == 'pilz_ptp') & r.success]
    gk = {x['id']: x for st in goals for x in goals[st].values()}
    rat = []
    for _, row in cap.iterrows():
        x = gk.get(row.query_id)
        if x is not None and row.totg_s > 0:
            rat.append(row.totg_s / joint_bound(x['start_joints'], x['goal_joints']))
    if rat:
        print(f'margin {pad}: straight path TOTG / per-joint bound: median {np.median(rat):.3f}, '
              f'p95 {np.quantile(rat, .95):.3f}, max {np.max(rat):.3f} (n={len(rat)})')

t = pd.DataFrame(out)
pd.set_option('display.width', 250)
print(t.to_string(index=False))
t.to_csv(HERE + '/place_table.csv', index=False)

# time saved: direct place -> pre-grasp vs. place -> capture (straight) -> pre-grasp, same goal
print('\nplace -> capture bound (s):', {k: round(joint_bound(v, CAPTURE), 2) for k, v in PLACE.items()})
for pad in pads:
    r, goals = load(pad)
    feas = set(r[(r.planner == 'BiTRRT') & r.success].plan_key)
    cap = r[(r.start_name == 'capture') & r.success & (r.planner == 'BiTRRT') & (r.repeat < 3)]
    cap_t = {}
    for _, row in cap.iterrows():
        cap_t.setdefault((round(row.x, 4), round(row.y, 4), round(row.z, 4)), []).append(row.totg_s)
    for st in ['place', 'place_rot']:
        d = r[(r.start_name == st) & r.success & (r.planner == 'BiTRRT') & (r.repeat < 3) & r.plan_key.isin(feas)]
        best = d.loc[d.groupby('plan_key').totg_s.idxmin()]
        sav = []
        for _, row in best.iterrows():
            k = (round(row.x, 4), round(row.y, 4), round(row.z, 4))
            if k in cap_t:
                sav.append((row.totg_s, min(cap_t[k])))
        if sav:
            a = np.array(sav)
            print(f'margin {pad} {st}: n {len(a)}, direct (BiTRRT x3) {np.median(a[:, 0]):.2f} s, '
                  f'capture -> pre-grasp {np.median(a[:, 1]):.2f} s (plus place -> capture)')

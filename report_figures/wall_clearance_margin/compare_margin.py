#!/usr/bin/env python3
"""Planner comparison, blocked starts, 0 cm (old run) vs. 2 cm margin, on the pairs that are
feasible at 2 cm. Criteria: success, execution time (TOTG, 100%), clearance (exact meshes),
plus planning time, joint path ratio, repeat spread, and best-of-k for the samplers."""
import sys, glob, gzip, json
import numpy as np, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # outputs next to the script

PB = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark'
OLD = f'{PB}/blocked_10cm/blocked'
NEW = sys.argv[1] if len(sys.argv) > 1 else f'{PB}/blocked_10cm_margin_pad0.02/blocked'
OUT = sys.argv[2] if len(sys.argv) > 2 else HERE + '/compare_margin'


def load(folder, res_glob, post_csv, paths_glob):
    r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{folder}/{res_glob}'))])
    r = r.drop_duplicates(['plan_key', 'planner', 'repeat'])
    p = pd.read_csv(post_csv).drop_duplicates(['plan_key', 'planner', 'repeat'])
    r = r.merge(p, on=['plan_key', 'planner', 'repeat'], how='left')
    tcp = {}
    for f in sorted(glob.glob(f'{folder}/{paths_glob}')):
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                e = json.loads(line)
                tcp[(e['plan_key'], e['planner'], e['repeat'])] = np.array(e['tcp'])
    return r, tcp


def resample(P, n=50):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    if s[-1] < 1e-9:
        return np.repeat(P[:1], n, 0)
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, P[:, i]) for i in range(3)], 1)


def spread(paths):
    """mean pointwise distance (mm) between the TCP paths, averaged over pairs"""
    if len(paths) < 2:
        return np.nan
    R = [resample(p) for p in paths]
    d = [np.mean(np.linalg.norm(R[i] - R[j], axis=1)) for i in range(len(R)) for j in range(i + 1, len(R))]
    return 1000 * float(np.mean(d))


old, tcp_old = load(OLD, 'results_20261110_090941.csv', f'{OLD}/paths_20261110_090941_post_metrics.csv',
                    'paths_20261110_090941.jsonl.gz')
new, tcp_new = load(NEW, 'results_*.csv', f'{NEW}/post_metrics.csv', 'paths_*.jsonl.gz')

# feasible at 2 cm = BiTRRT found a plan at least once (all its failures are goal-in-margin timeouts)
feas = set(new[(new.planner == 'BiTRRT') & new.success].plan_key)
allk = set(new.plan_key)
print(f'pairs: {len(allk)}, feasible at margin: {len(feas)}')

PL = ['RRTConnect', 'BiTRRT', 'RRTstar@1', 'RRTstar@5', 'chomp', 'pilz_ptp']
rows = []
for cond, df, tcp in (('0 cm', old, tcp_old), ('2 cm', new, tcp_new)):
    for pl in PL:
        g = df[(df.planner == pl) & df.plan_key.isin(feas)]
        if not len(g):
            continue
        g5 = g[g.repeat < 5]  # same repeats as the old run
        ok = g5[g5.success]
        sp = [spread([tcp[(k, pl, r)] for r in gg.repeat if (k, pl, r) in tcp])
              for k, gg in ok.groupby('plan_key')]
        rows.append(dict(cond=cond, planner=pl, n=len(g5), success=100 * g5.success.mean(),
                         plan_s=ok.planning_time_s.median(),
                         totg_med=ok.totg_s.median(), totg_p95=ok.totg_s.quantile(.95),
                         clear_med=ok.clear_mm.median(), clear_p5=ok.clear_mm.quantile(.05),
                         clear_min=ok.clear_mm.min(), neg=100 * (ok.clear_mm < 0).mean(),
                         ratio_med=ok.path_ratio.median(), ratio_p95=ok.path_ratio.quantile(.95),
                         spread=np.nanmedian(sp) if sp else np.nan))
t = pd.DataFrame(rows).round(2)
pd.set_option('display.width', 250)
print(t.to_string(index=False))
t.to_csv(f'{OUT}_table.csv', index=False)

# best-of-k on execution time (2 cm run, 20 repeats, in the order they were planned)
print('\nbest-of-k (2 cm, feasible pairs): median / p95 TOTG (s), median summed planning time (s)')
bk = []
for pl in ['BiTRRT', 'RRTConnect']:
    g = new[(new.planner == pl) & new.plan_key.isin(feas) & new.success].sort_values('repeat')
    for k in (1, 2, 3, 5, 10, 20):
        best, pt = [], []
        for key, gg in g.groupby('plan_key'):
            h = gg[gg.repeat < k]
            best.append(h.totg_s.min())
            pt.append(h.planning_time_s.sum())
        bk.append(dict(planner=pl, k=k, totg_med=np.median(best), totg_p95=np.quantile(best, .95),
                       plan_sum_med=np.median(pt)))
b = pd.DataFrame(bk).round(3)
print(b.to_string(index=False))
b.to_csv(f'{OUT}_bestofk.csv', index=False)

# paired: per pair median TOTG at 2 cm vs 0 cm, per sampler
print('\nper-pair change 0 -> 2 cm (median over repeats 0-4, then median over pairs)')
for pl in ['RRTConnect', 'BiTRRT', 'RRTstar@1']:
    a = old[(old.planner == pl) & old.success & old.plan_key.isin(feas)].groupby('plan_key').totg_s.median()
    c = new[(new.planner == pl) & new.success & (new.repeat < 5) & new.plan_key.isin(feas)].groupby('plan_key').totg_s.median()
    j = pd.concat([a, c], axis=1, keys=['o', 'n']).dropna()
    print(f'  {pl}: pairs {len(j)}, TOTG {j.o.median():.2f} -> {j.n.median():.2f} s, '
          f'median ratio {(j.n / j.o).median():.2f}')

# head-to-head at 2 cm: per pair, BiTRRT vs RRTConnect median TOTG
a = new[(new.planner == 'BiTRRT') & new.success & (new.repeat < 5)].groupby('plan_key').totg_s.median()
c = new[(new.planner == 'RRTConnect') & new.success & (new.repeat < 5)].groupby('plan_key').totg_s.median()
j = pd.concat([a, c], axis=1, keys=['b', 'c']).dropna()
print(f'\n2 cm head-to-head pairs {len(j)}: BiTRRT faster in {(j.b < j.c).mean() * 100:.0f}% of pairs, '
      f'median per-pair ratio BiTRRT/RRTConnect {(j.b / j.c).median():.2f}')

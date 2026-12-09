#!/usr/bin/env python3
"""Blocked starts: 0 cm (old run) vs 1 cm vs 2 cm margin.
Same pairs for all margins = pairs feasible at 2 cm (BiTRRT solved them at least once),
plus 1 cm on all pairs that are feasible at 1 cm.
Criteria: success, execution time (TOTG @100%), clearance (exact meshes); best-of-3 for samplers."""
import glob
import numpy as np, pandas as pd
import os
HERE = os.path.dirname(os.path.abspath(__file__))  # outputs next to the script

PB = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark'


def load(folder, res_glob, post_csv):
    r = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{folder}/{res_glob}'))])
    r = r.drop_duplicates(['plan_key', 'planner', 'repeat'], keep='last')
    p = pd.read_csv(post_csv).drop_duplicates(['plan_key', 'planner', 'repeat'], keep='last')
    return r.merge(p, on=['plan_key', 'planner', 'repeat'], how='left')


D = {
    '0 cm': load(f'{PB}/blocked_10cm/blocked', 'results_20261110_090941.csv',
                 f'{PB}/blocked_10cm/blocked/paths_20261110_090941_post_metrics.csv'),
    '1 cm': load(f'{PB}/blocked_10cm_margin_pad0.01/blocked', 'results_*.csv',
                 f'{PB}/blocked_10cm_margin_pad0.01/blocked/post_metrics.csv'),
    '2 cm': load(f'{PB}/blocked_10cm_margin_pad0.02/blocked', 'results_*.csv',
                 f'{PB}/blocked_10cm_margin_pad0.02/blocked/post_metrics.csv'),
}
feas2 = set(D['2 cm'][(D['2 cm'].planner == 'BiTRRT') & D['2 cm'].success].plan_key)
feas1 = set(D['1 cm'][(D['1 cm'].planner == 'BiTRRT') & D['1 cm'].success].plan_key)
print(f'pairs feasible: 2 cm {len(feas2)}, 1 cm {len(feas1)}, of {D["1 cm"].plan_key.nunique()}')

PL = ['RRTConnect', 'BiTRRT', 'RRTstar@1', 'chomp', 'pilz_ptp']


def row(cond, df, keys, pl, k=1):
    g = df[(df.planner == pl) & df.plan_key.isin(keys) & (df.repeat < 5)]
    if not len(g):
        return None
    ok = g[g.success]
    r = dict(cond=cond, planner=pl, n=len(g), success=100 * g.success.mean(),
             plan_s=ok.planning_time_s.median(), totg_med=ok.totg_s.median(),
             totg_p95=ok.totg_s.quantile(.95), clear_med=ok.clear_mm.median(),
             clear_p5=ok.clear_mm.quantile(.05), clear_min=ok.clear_mm.min(),
             neg=100 * (ok.clear_mm < 0).mean(), ratio_med=ok.path_ratio.median())
    return r


rows = []
for keys, tag in ((feas2, 'pairs feasible at 2 cm'), (feas1, 'pairs feasible at 1 cm')):
    for cond, df in D.items():
        if tag.endswith('1 cm') and cond == '2 cm':
            continue
        for pl in PL:
            r = row(cond, df, keys, pl)
            if r:
                r['set'] = tag
                rows.append(r)
t = pd.DataFrame(rows).round(2)
pd.set_option('display.width', 250)
for tag, g in t.groupby('set', sort=False):
    print(f'\n== {tag}')
    print(g.drop(columns='set').to_string(index=False))
t.to_csv(HERE + '/compare3_table.csv', index=False)

print('\nbest-of-k (median / p95 TOTG s, median summed planning s), pairs feasible at 2 cm')
bk = []
for cond in ('1 cm', '2 cm'):
    df = D[cond]
    for pl in ('BiTRRT', 'RRTConnect'):
        g = df[(df.planner == pl) & df.plan_key.isin(feas2) & df.success]
        for k in (1, 3, 5):
            h = g[g.repeat < k].groupby('plan_key')
            best, pt = h.totg_s.min(), h.planning_time_s.sum()
            bk.append(dict(cond=cond, planner=pl, k=k, totg_med=best.median(),
                           totg_p95=best.quantile(.95), plan_sum=pt.median(),
                           clear_p5=g[g.repeat < k].clear_mm.quantile(.05)))
b = pd.DataFrame(bk).round(3)
print(b.to_string(index=False))
b.to_csv(HERE + '/compare3_bestofk.csv', index=False)

print('\nhead-to-head BiTRRT vs RRTConnect (per pair median TOTG, repeats 0-4), pairs feasible at 2 cm')
for cond, df in D.items():
    s = df[df.success & (df.repeat < 5) & df.plan_key.isin(feas2)]
    a = s[s.planner == 'BiTRRT'].groupby('plan_key').totg_s.median()
    c = s[s.planner == 'RRTConnect'].groupby('plan_key').totg_s.median()
    j = pd.concat([a, c], axis=1, keys=['b', 'c']).dropna()
    print(f'  {cond}: pairs {len(j)}, BiTRRT faster in {(j.b < j.c).mean() * 100:.0f}%, '
          f'median ratio {(j.b / j.c).median():.2f}')

print('\npenetrating paths per margin (all successful plans, all pairs)')
for cond, df in D.items():
    s = df[df.success & df.planner.isin(['RRTConnect', 'BiTRRT', 'RRTstar@1'])]
    print(f'  {cond}: ' + ', '.join(f'{pl} {100 * (g.clear_mm < 0).mean():.1f}% (min {g.clear_mm.min():.1f} mm)'
                                     for pl, g in s.groupby('planner')))

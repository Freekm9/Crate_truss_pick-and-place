import sys, glob, pandas as pd, numpy as np
D = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
r = pd.concat([pd.read_csv(f) for f in glob.glob(f'{D}/results_*.csv')]).drop_duplicates(['plan_key', 'planner', 'repeat'])
p = pd.read_csv(f'{D}/post_metrics.csv').drop_duplicates(['plan_key', 'planner', 'repeat'])
r = r.merge(p, on=['plan_key', 'planner', 'repeat'])
for pl in ['BiTRRT', 'RRTConnect']:
    g = r[(r.planner == pl) & r.success & (r.repeat < K)]
    best = g.loc[g.groupby('plan_key').totg_s.idxmin()]
    ps = g.groupby('plan_key').planning_time_s.sum()
    print(pl, f'best-of-{K}: n {len(best)} totg {best.totg_s.median():.2f} [{best.totg_s.quantile(.95):.2f}] '
          f'plan_sum {ps.median():.2f} clear {best.clear_mm.median():.1f} [{best.clear_mm.quantile(.05):.1f}] '
          f'neg {(best.clear_mm < 0).mean() * 100:.1f}% ratio {best.path_ratio.median():.2f} [{best.path_ratio.quantile(.95):.2f}]')

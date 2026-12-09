import pandas as pd, numpy as np
R = '/root/Crate_truss_pick-and-place/experiments'
met = pd.read_csv(f'{R}/planning_metrics/metrics.csv', parse_dates=['timestamp'])
for exp, fing in (('e4', '10cm'), ('e4_finger5cm', '5cm')):
    att = pd.read_csv(f'{R}/{exp}/attempts.csv', parse_dates=['timestamp']).sort_values('timestamp')
    rows = []
    for (run, method, cond), a in att.groupby(['run_id', 'method', 'condition']):
        ts = a.timestamp.tolist()
        for t0, t1 in zip(ts[:-1], ts[1:]):
            m = met[(met.timestamp > t0) & (met.timestamp <= t1)]
            rows.append(dict(method=method, cond=cond, cycle=(t1 - t0).total_seconds(),
                             plan=m.planning_duration_s.fillna(0).sum(), exe=m.execution_duration_s.fillna(0).sum(),
                             n_moves=len(m), pre=m[m.movement.str.contains('pre_grasp')].execution_duration_s.sum()))
    d = pd.DataFrame(rows)
    d['robot'] = d.plan + d.exe
    print(f'== {fing}: cycles {len(d)}, cycles with no logged moves {(d.n_moves == 0).sum()}')
    print(d.groupby('method')[['cycle', 'robot', 'plan', 'exe', 'pre', 'n_moves']].median().round(2))
    print('movement types:', met[(met.timestamp >= att.timestamp.min()) & (met.timestamp <= att.timestamp.max())].movement.value_counts().to_dict())

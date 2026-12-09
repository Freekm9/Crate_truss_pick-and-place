"""Split a multi-start planner run (e.g. blocked_10cm) into one 'set' per start pose, so the
path viewer can treat every start as its own move in the Move menu without changes to build.py.

    python3 split_by_start.py <run dir>     -> <run dir>/by_start/{<start>/...,manifest.csv}

Reads <run dir>/manifest.csv (set,variant,results); writes per start a filtered queries.json,
results_*.csv and paths_*.jsonl.gz, and a manifest whose set column is the start name.
"""
import gzip, json, os, sys
import pandas as pd

run = os.path.abspath(sys.argv[1])
out = os.path.join(run, 'by_start')
m = pd.read_csv(os.path.join(run, 'manifest.csv'))
rows = []
for set_name in m['set'].unique():
    qj = json.load(open(os.path.join(run, set_name, 'queries.json')))
    starts = sorted({q['start_name'] for q in qj['queries']})
    for s in starts:
        os.makedirs(os.path.join(out, s), exist_ok=True)
        sub = dict(qj, queries=[q for q in qj['queries'] if q['start_name'] == s])
        json.dump(sub, open(os.path.join(out, s, 'queries.json'), 'w'))
    for _, r in m[m['set'] == set_name].iterrows():
        d = pd.read_csv(r['results'])
        key_start = dict(d[['plan_key', 'start_name']].drop_duplicates().values)
        base = os.path.basename(r['results'])
        paths_in = r['results'].replace('results_', 'paths_').replace('.csv', '.jsonl.gz')
        outs = {s: gzip.open(os.path.join(out, s, base.replace('results_', 'paths_').replace('.csv', '.jsonl.gz')), 'wt')
                for s in starts}
        with gzip.open(paths_in, 'rt') as f:
            for line in f:
                s = key_start.get(json.loads(line)['plan_key'])
                if s in outs:
                    outs[s].write(line)
        for s in starts:
            outs[s].close()
            p = os.path.join(out, s, base)
            d[d['start_name'] == s].to_csv(p, index=False)
            rows.append({'set': s, 'variant': r['variant'], 'results': p})
pd.DataFrame(rows).to_csv(os.path.join(out, 'manifest.csv'), index=False)
print(len(rows), 'rows ->', os.path.join(out, 'manifest.csv'))

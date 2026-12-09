"""Build the data files for the planner path viewer page.

Reads the planner-quality runs (manifest.csv per dataset: point set + finger length), keeps the
simplified and raw variants, and writes per (dataset, set, move) JSON chunks with every saved path
(joint waypoints + retimed time stamps, compressed with a time-aware Douglas-Peucker in
joint space) and its metrics, plus index.json (queries, per-goal stats, per-move summary) and
clouds/ (truss points).
"""
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = '/root/Crate_truss_pick-and-place'
RUNS = {'10': f'{ROOT}/experiments/planner_benchmark/quality_20261020/manifest.csv',
        '5': f'{ROOT}/experiments/planner_benchmark/quality_finger5cm/manifest.csv',
        'low10': f'{ROOT}/experiments/planner_benchmark/quality_low_10cm/manifest.csv',
        'low5': f'{ROOT}/experiments/planner_benchmark/quality_low_5cm/manifest.csv',
        'lowf5': f'{ROOT}/experiments/planner_benchmark/quality_low_filtered_5cm/manifest.csv',
        'lowf10': f'{ROOT}/experiments/planner_benchmark/quality_low_filtered_10cm/manifest.csv',
        'lowf0': f'{ROOT}/experiments/planner_benchmark/quality_low_filtered_0cm/manifest.csv',
        # blocked starts (10 Nov): one set per start pose, made by split_by_start.py
        'blk10': f'{ROOT}/experiments/planner_benchmark/blocked_10cm/by_start/manifest.csv'}
VARIANTS = ('simplified', 'raw')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site', 'data')
METRICS = ['planning_time_s', 'exec_time_s', 'joint_path_length', 'path_ratio', 'ee_path_length_m',
           'ee_max_dev_m', 'min_clearance_mm', 'min_contents_clearance_mm', 'joint_waste_rad', 'jerk_rms']
BUCKET = 6  # goals per data file
BUCKETS = {'lowf5': 12, 'lowf10': 12, 'lowf0': 12, 'low10': 24, 'low5': 24, 'blk10': 20}  # larger files: the published artifact holds at most 511 files
TOL = 0.002  # rad, max joint error of the compressed path at any original sample


def generator(method):
    return method if method in ('topdown', 'tilted') else 'forced'


def summarize(d, suffix, out):
    """Per move and planner over the whole set: success per goal generator (one row per generator's
    query, so a goal shared by two generators counts for both) and medians over the unique goals."""
    for (move, planner), sub in d.groupby(['move', 'planner']):
        rec = out.setdefault(move, {}).setdefault(planner + suffix, {'gen': {}})
        for method, g in sub.groupby('method'):
            c = rec['gen'].setdefault(generator(method), [0, 0])
            c[0] += int(g['success'].sum())
            c[1] += len(g)
        u = sub.drop_duplicates(['plan_key', 'repeat'])
        ok = u[u['success']]
        fails = u[~u['success']]['plan_key'].nunique()
        rec.update(goals=int(u['plan_key'].nunique()), goals_failed=int(fails), plans=len(u), plans_ok=len(ok),
                   plan=clean(ok['planning_time_s'].median()), exec=clean(ok['exec_time_s'].median()),
                   tcp=clean(ok['ee_path_length_m'].median()), ratio=clean(ok['path_ratio'].median()),
                   dev95=clean(ok['ee_max_dev_m'].quantile(0.95)),
                   clear=clean(ok['min_contents_clearance_mm'].median()))


def compress(t, q):
    """Indices to keep so that linear interpolation of q over t stays within TOL."""
    keep = {0, len(t) - 1}
    stack = [(0, len(t) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        span = t[b] - t[a]
        w = (t[a + 1:b] - t[a]) / span if span > 0 else np.linspace(0, 1, b - a + 1)[1:-1]
        interp = q[a] + w[:, None] * (q[b] - q[a])
        err = np.abs(q[a + 1:b] - interp).max(axis=1)
        i = int(err.argmax())
        if err[i] > TOL:
            m = a + 1 + i
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted(keep)


def cloud_name(path):
    """Name of a cloud's data file. The filtered scans keep the original scan names, so they get a prefix."""
    name = os.path.basename(path).replace('.pcd', '')
    return f'filtered_{name}' if 'low_filtered' in path else name


def clean(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return round(float(v), 4)


def main(only=None):
    """Build all runs, or with run names only those, added to the existing index.json."""
    os.makedirs(OUT, exist_ok=True)
    index = json.load(open(os.path.join(OUT, 'index.json'))) if only else {'fingers': {}}
    clouds_used = set()
    for finger, manifest in RUNS.items():
        if only and finger not in only:
            continue
        m = pd.read_csv(manifest)
        m = m[m['variant'].isin(VARIANTS)]
        chunks, queries, tcp_z, summary = {}, {}, None, {}
        for set_name, results in m.drop_duplicates('set')[['set', 'results']].values:
            qj = json.load(open(os.path.join(os.path.dirname(results), 'queries.json')))
            tcp_z = qj['meta']['hand_tcp_offset_m']
            place = qj['meta']['place']
            for qq in qj['queries']:
                rec = queries.setdefault((set_name, qq['move']), {}).setdefault(qq['point_id'], {
                    'pid': qq['point_id'], 'x': qq['x'], 'y': qq['y'], 'z': qq['z'], 'wall': qq['wall_dist_m'],
                    'cloud': cloud_name(qq['cloud']), 'goals': []})
                clouds_used.add(qq['cloud'])
                rec['goals'].append({'method': qq['method'], 'reachable': qq['reachable'],
                                     'reason': qq['unreachable_reason'] or '', 'yaw': qq['yaw_deg'],
                                     'tilt': [qq['tilt_x_deg'], qq['tilt_y_deg']], 'id': qq['id'],
                                     'goal_joints': qq['goal_joints'], 'start': qq['start_name']})
        for _, r in m.iterrows():
            d = pd.read_csv(r['results'])
            d['success'] = d['success'].astype(str).str.lower() == 'true'
            d.loc[d['planner'] == 'RRTstar', 'planner'] = 'RRTstar@5'
            # plan_key per query id (a key is shared by the generators when the goals are equal)
            keymap = dict(d[['query_id', 'plan_key']].drop_duplicates().values)
            summarize(d, '' if r['variant'] == 'simplified' else '·raw', summary.setdefault(r['set'], {}))
            for qs in [v for (s, _), v in queries.items() if s == r['set']]:
                for qrec in qs.values():
                    for g in qrec['goals']:
                        if g['id'] in keymap:
                            g['key'] = keymap[g['id']]
            u = d.drop_duplicates(['plan_key', 'planner', 'repeat'])
            suffix = '' if r['variant'] == 'simplified' else '·raw'
            met = {}
            for row in u.itertuples(index=False):
                rd = row._asdict()
                met[(rd['plan_key'], rd['planner'] + suffix, int(rd['repeat']))] = rd
            p = r['results'].replace('results_', 'paths_').replace('.csv', '.jsonl.gz')
            seen = set()
            with gzip.open(p, 'rt') as f:
                for line in f:
                    rec = json.loads(line)
                    pl = ('RRTstar@5' if rec['planner'] == 'RRTstar' else rec['planner']) + suffix
                    key, rep = rec['plan_key'], int(rec['repeat'])
                    move = key.split(':')[0]
                    q = np.array(rec['waypoints'], float)
                    t = np.array(rec.get('t') or np.linspace(0, 1, len(q)), float)
                    if len(t) != len(q):
                        t = np.linspace(0, t[-1] if len(t) else 1, len(q))
                    keep = compress(t, q)
                    # Delta-coded: t in ms, q in mrad (per joint along the path)
                    ti = np.round(t[keep] * 1000).astype(int)
                    qi = np.round(q[keep] * 1000).astype(int)
                    entry = {'r': rep, 't': np.diff(ti, prepend=0).tolist(),
                             'q': np.diff(qi, axis=0, prepend=np.zeros((1, 7), int)).ravel().tolist()}
                    mrow = met.get((key, pl, rep))
                    if mrow:
                        entry['m'] = {k: clean(mrow.get(k)) for k in METRICS}
                    ch = chunks.setdefault((r['set'], move), {})
                    ch.setdefault(key, {}).setdefault(pl, {'paths': [], 'fail': []})['paths'].append(entry)
                    seen.add((key, pl, rep))
            for (key, pl, rep), rd in met.items():
                if not rd['success'] and (key, pl, rep) not in seen:
                    move = key.split(':')[0]
                    ch = chunks.setdefault((r['set'], move), {})
                    ch.setdefault(key, {}).setdefault(pl, {'paths': [], 'fail': []})['fail'].append(
                        {'r': rep, 'err': clean(rd.get('error_code')), 'why': rd.get('pink_reason') if
                         isinstance(rd.get('pink_reason'), str) else None})
        fin = {'tcp_z': tcp_z, 'place': place, 'sets': {}}
        for (set_name, move), ch in sorted(chunks.items()):
            # Small files of BUCKET goals each, so the page loads only the selected goal's paths;
            # the crate map colours come from the per-goal summary in the index
            keys = sorted(ch)
            bucket, stats = {}, {}
            size = BUCKETS.get(finger, BUCKET)
            for b in range(0, len(keys), size):
                part = {k: ch[k] for k in keys[b:b + size]}
                name = f'f{finger}_{set_name}_{move}_{b // size}.json'
                with open(os.path.join(OUT, name), 'w') as f:
                    json.dump(part, f, separators=(',', ':'))
                for k in part:
                    bucket[k] = name
            for k, e in ch.items():
                lens = [p['m']['ee_path_length_m'] for pl, v in e.items() if not pl.endswith('·raw') and pl != 'pink'
                        for p in v['paths'] if p.get('m') and p['m'].get('ee_path_length_m')]
                fail = sum(len(v['fail']) for pl, v in e.items() if not pl.endswith('·raw') and pl != 'pink')
                by_planner = {pl: [len(v['fail']), len(v['paths']) + len(v['fail'])] for pl, v in e.items() if v['fail']}
                stats[k] = [round(max(lens) / min(lens), 3) if lens else 1, fail, by_planner]
            qs = []
            for qrec in queries.get((set_name, move), {}).values():
                goals = [{k: g[k] for k in ('method', 'reachable', 'reason', 'yaw', 'tilt', 'key') if k in g}
                         for g in qrec['goals']]
                qs.append({**{k: qrec[k] for k in ('pid', 'x', 'y', 'z', 'wall', 'cloud')}, 'goals': goals})
            grasp = {}
            for qrec in queries.get((set_name, move), {}).values():
                for g in qrec['goals']:
                    c = grasp.setdefault(generator(g['method']), [0, 0, 0])
                    c[0] += int(bool(g['reachable']))
                    c[1] += 1
                    c[2] += int(bool(g['reachable']) and any(abs(a) > 0.5 for a in g['tilt']))
            fin['sets'].setdefault(set_name, {})[move] = {
                'files': bucket, 'stats': stats, 'queries': qs,
                'summary': {'grasp': grasp, 'planners': summary.get(set_name, {}).get(move, {})}}
            print(finger, set_name, move, len(ch), 'keys', len(set(bucket.values())), 'files')
        index['fingers'][finger] = fin
    with open(os.path.join(OUT, 'index.json'), 'w') as f:
        json.dump(index, f, separators=(',', ':'))
    # Truss clouds: crop to the crate interior, 8 mm voxels, colour kept
    os.makedirs(os.path.join(OUT, 'clouds'), exist_ok=True)
    for c in sorted(clouds_used):
        pts = np.loadtxt(c, skiprows=11, usecols=(0, 1, 2, 3))
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        inside = (x > 0.335) & (x < 0.585) & (y > -0.08) & (y < 0.28) & (z > 0.008) & (z < 0.2)
        pts = pts[inside]
        vox = np.floor(pts[:, :3] / 0.008).astype(int)
        _, first = np.unique(vox, axis=0, return_index=True)
        pts = pts[first]
        rgb = pts[:, 3].astype(np.uint32)
        with open(os.path.join(OUT, 'clouds', cloud_name(c) + '.json'), 'w') as f:
            json.dump({'p': [int(round(v * 1000)) for v in pts[:, :3].ravel()],
                       'c': [int(v) & 0xFFFFFF for v in rgb]}, f, separators=(',', ':'))
        print('cloud', c, len(pts))


if __name__ == '__main__':
    main(sys.argv[1:] or None)

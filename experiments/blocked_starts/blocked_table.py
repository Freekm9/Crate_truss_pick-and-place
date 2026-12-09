#!/usr/bin/env python3
"""Planner metrics split by whether the straight joint path was blocked.

    python3 blocked_table.py <experiment dir with manifest.csv> [--csv out.csv]

A start/goal pair is 'blocked' when Pilz PTP (exactly the straight joint-space path)
failed on it with a collision (error -2), 'free' when PTP succeeded in every repeat;
pairs where PTP failed for another reason are left out. Only the 'simplified' and 'raw'
stages are used. Per (start, blocked/free, planner): pairs, success, and the medians
over successful plans of the path metrics; 'repeat range' is the median over pairs of
the max - min joint path length between the repeats of the same pair (0 = the same
path every time). Works on any planner_benchmark results (e.g. the
quality_low_filtered_* runs too).
"""
import argparse
import collections
import csv
import os
import statistics
import sys

OK = ('1', 'True', 'true')
PLANNERS = ['RRTConnect', 'BiTRRT', 'RRTstar@1', 'RRTstar@5', 'chomp', 'pilz_ptp', 'pilz_lin', 'pink']
METRICS = [  # column, header, scale, format
    ('planning_time_s', 'plan s', 1, '{:.3f}'),
    ('exec_time_s', 'exec s', 1, '{:.2f}'),
    ('path_ratio', 'joint ratio', 1, '{:.3f}'),
    ('ee_ratio', 'TCP ratio', 1, '{:.3f}'),
    ('ee_max_dev_m', 'TCP dev mm', 1000, '{:.0f}'),
    ('joint_waste_rad', 'waste rad', 1, '{:.2f}'),
    ('jerk_rms', 'jerk', 1, '{:.1f}'),
    ('min_clearance_mm', 'wall mm', 1, '{:.0f}'),
]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()
    man = list(csv.DictReader(open(os.path.join(args.dir, 'manifest.csv'))))
    rows = []
    for m in man:
        if m['variant'] in ('simplified', 'raw'):
            for r in csv.DictReader(open(m['results'])):
                r['_var'] = m['variant']
                rows.append(r)
    ptp = collections.defaultdict(list)
    for r in rows:
        if r['planner'] == 'pilz_ptp' and r['_var'] == 'simplified':
            ptp[r['plan_key']].append('free' if r['success'] in OK else 'blocked' if r['error_code'] == '-2' else 'other')
    status = {k: 'blocked' if 'blocked' in v else 'free' if all(x == 'free' for x in v) else 'other'
              for k, v in ptp.items()}

    groups = collections.defaultdict(list)
    for r in rows:
        st = status.get(r['plan_key'])
        if st in ('free', 'blocked'):
            label = r['planner'] + (' (raw)' if r['_var'] == 'raw' else '')
            groups[(r.get('start_name', ''), st, label)].append(r)
    for start in sorted({k[0] for k in groups}) + ['ALL']:
        for st in ('blocked', 'free'):
            keys = [k for k in groups if (start == 'ALL' or k[0] == start) and k[1] == st]
            if not keys:
                continue
            npairs = len({r['plan_key'] for k in keys for r in groups[k]})
            print(f"\n== start {start}, straight path {st}: {npairs} start/goal pairs")
            hdr = ['planner', 'success'] + [h for _, h, _, _ in METRICS] + ['repeat range rad']
            print('  '.join(f'{h:>12s}' for h in hdr))
            labels = sorted({k[2] for k in keys}, key=lambda l: (l.endswith('(raw)'), PLANNERS.index(l.split(' ')[0])
                                                                if l.split(' ')[0] in PLANNERS else 99))
            for label in labels:
                rs = [r for k in keys if k[2] == label for r in groups[k]]
                okr = [r for r in rs if r['success'] in OK]
                cells = [label, f'{100 * len(okr) / len(rs):.0f}% of {len(rs)}']
                for col, _, scale, fmt in METRICS:
                    vals = [num(r.get(col)) for r in okr]
                    vals = [v * scale for v in vals if v is not None]
                    cells.append(fmt.format(statistics.median(vals)) if vals else '-')
                per_pair = collections.defaultdict(list)
                for r in okr:
                    if num(r['joint_path_length']) is not None:
                        per_pair[r['plan_key']].append(num(r['joint_path_length']))
                spans = [max(v) - min(v) for v in per_pair.values() if len(v) > 1]
                cells.append(f'{statistics.median(spans):.3f}' if spans else '-')
                print('  '.join(f'{c:>12s}' for c in cells))
                if args.csv:
                    with open(args.csv, 'a', newline='') as f:
                        csv.writer(f).writerow([start, st] + cells)


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Removes floating clusters from the low-in-the-crate scans: connected pieces of points inside the crate footprint (1 cm voxels) that lie entirely
above the crate rim. In all 10 scans that is mainly the same two blobs of about 2x2 cm at z 20-26 cm, also in the empty-crate scan, so not trusses,
plus at most a few hundred points of small pieces just above the rim.
Pieces that reach down to the rim or below (trusses, wall fragments) stay. Originals are untouched: writes experiments/full_crate_clouds_low_filtered/
(same file names) and experiments/hard_points/points_low_filtered.json (same points, clouds pointing to the filtered scans)."""
import json, os, sys
import numpy as np
from scipy import ndimage as nd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); EXP = os.path.join(ROOT, 'experiments')
SRC = os.path.join(EXP, 'full_crate_clouds_low'); DST = os.path.join(EXP, 'full_crate_clouds_low_filtered'); RIM = 0.14; VOX = 0.01; MIN_Z = 0.005; MAX_Z = 0.40
x0, x1, y0, y1 = .335, .585, -.08, .28
def floating(c):
    """Indices of the points to remove, and a description of each removed piece."""
    k = np.where((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1) & (c[:, 2] > MIN_Z) & (c[:, 2] < MAX_Z))[0]; p = c[k]
    ijk = np.floor((p[:, :3]-[x0, y0, 0])/VOX).astype(int); G = np.zeros(ijk.max(0)+1, bool); G[tuple(ijk.T)] = True
    L, n = nd.label(G, structure=np.ones((3, 3, 3))); lab = L[tuple(ijk.T)]; rm = []; pieces = []
    for i in range(1, n+1):
        s = np.where(lab == i)[0]
        if p[s, 2].min() > RIM:
            rm.append(k[s]); pieces.append(dict(n=len(s), x=[round(float(p[s, 0].min()), 3), round(float(p[s, 0].max()), 3)], y=[round(float(p[s, 1].min()), 3), round(float(p[s, 1].max()), 3)], z=[round(float(p[s, 2].min()), 3), round(float(p[s, 2].max()), 3)]))
    return (np.concatenate(rm) if rm else np.array([], int)), pieces
def read(path):
    with open(path) as f: lines = f.read().splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith('DATA'))+1
    return lines[:h], lines[h:], np.array([l.split() for l in lines[h:]], float)
if __name__ == '__main__':
    pts = json.load(open(os.path.join(EXP, 'hard_points', 'points_low.json'))); report = {}
    for src in pts['meta']['clouds']:
        head, body, c = read(src); bad = ~np.isfinite(c[:, :3]).all(1); c2 = c.copy(); c2[bad, :3] = 1e3  # NaN points are kept as they are, outside the box
        rm, pieces = floating(c2); keep = np.ones(len(c), bool); keep[rm] = False
        out = src.replace(SRC, DST); os.makedirs(os.path.dirname(out), exist_ok=True); n = int(keep.sum())
        head = [('WIDTH %d' % n if l.startswith('WIDTH') else 'POINTS %d' % n if l.startswith('POINTS') else l) for l in head]
        with open(out, 'w') as f: f.write('\n'.join(head+[l for l, k in zip(body, keep) if k])+'\n')
        report[os.path.basename(src)] = dict(removed=int(len(rm)), of=len(c), pieces=pieces); print(os.path.basename(src), 'removed', len(rm), 'of', len(c), [(q['n'], q['x'], q['y'], q['z']) for q in pieces], flush=True)
    for p in pts['points']: p['cloud'] = p['cloud'].replace(SRC, DST)
    pts['meta']['clouds'] = [c.replace(SRC, DST) for c in pts['meta']['clouds']]; pts['meta']['floating_filter'] = dict(rule='connected pieces inside the crate footprint entirely above the rim', rim_m=RIM, voxel_m=VOX, report=report)
    json.dump(pts, open(os.path.join(EXP, 'hard_points', 'points_low_filtered.json'), 'w'), indent=1); print('points', len(pts['points']))

#!/usr/bin/env python3
"""Rotating 3D view of crate reachability: every sampled low grasp point coloured by how it
is reachable (top-down / only by tilting / not), plus real gripper poses at two example
points (a point in the middle and one against a wall). Where top-down fails, the top-down
gripper is drawn in red (colliding) next to the tilted one that works.

    python3 reachability_3d_gif.py FINGER_CM [OUT_DIR]      -> reachability_3d_<cm>cm.gif/.png
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial.transform import Rotation as R

FINGER_CM = int(sys.argv[1]) if len(sys.argv) > 1 else 5
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
BENCH = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark/quality_low_filtered_{}cm/{}/queries.json'
# Example points (same ids at every finger length): middle of the crate, and 1.7 cm from a wall
MIDDLE_ID, WALL_ID = None, None   # picked below

HAND_LEN, HAND_W, HAND_H, TIP_BELOW_BODY = 0.204, 0.063, 0.066, 0.0374
FINGER_W, FINGER_D, OPEN = 0.016, 0.018, 0.045
WALLS = [(0.3275, 0.1000, 0.07, 0.015, 0.39, 0.14), (0.5925, 0.1000, 0.07, 0.015, 0.39, 0.14),
         (0.4600, -0.0875, 0.07, 0.25, 0.015, 0.14), (0.4600, 0.2875, 0.07, 0.25, 0.015, 0.14)]
INK, MUTED, WALL = '#1f2328', '#6b6b6b', '#8a6d3b'
TOPDOWN, TILTED, NONE, BAD = '#2a78d6', '#eb6834', '#9a9a96', '#d6455d'


def load(fc):
    pts = {}
    for s in ('typical', 'edge', 'return'):
        for q in json.load(open(BENCH.format(fc, s)))['queries']:
            if q['move'] != 'pre_grasp' or q['method'] not in ('topdown', 'tilted'):
                continue
            p = pts.setdefault(q['point_id'], dict(x=q['x'], y=q['y'], z=q['z'], yaw=q['yaw_deg'],
                                                    wall=q['wall_dist_m'], topdown=None, tilted=None))
            if q['reachable']:
                p[q['method']] = q['grasp_pose']
    return pts


def cuboid(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    return v, [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]


def gripper_faces(pose, ext):
    """Faces of the hand body and fingers for a TCP pose [x y z qx qy qz qw] (TCP z = approach,
    y = opening axis, the hand body above the fingertips along -z)."""
    t, rot = np.array(pose[:3]), R.from_quat(pose[3:]).as_matrix()
    f = TIP_BELOW_BODY + ext / 100
    boxes = [cuboid((-HAND_W / 2, -HAND_LEN / 2, -f - HAND_H), (HAND_W / 2, HAND_LEN / 2, -f)),
             cuboid((-FINGER_D / 2, -OPEN / 2 - FINGER_W, -f), (FINGER_D / 2, -OPEN / 2, 0)),
             cuboid((-FINGER_D / 2, OPEN / 2, -f), (FINGER_D / 2, OPEN / 2 + FINGER_W, 0))]
    faces = []
    for v, idx in boxes:
        w = v @ rot.T + t
        faces += [[w[i] for i in face] for face in idx]
    return faces


def straight_down(p):
    """Top-down TCP pose at the point with the stem's yaw (as build_straight_down_pose)."""
    h = np.radians(p['yaw']) / 2
    return [p['x'], p['y'], p['z'], np.cos(h), np.sin(h), 0.0, 0.0]


def main():
    pts = load(FINGER_CM)
    ref = load(5)   # pick the example points on the 5 cm data, where they differ
    middle = max((k for k, p in ref.items() if p['topdown']), key=lambda k: ref[k]['wall'])
    wall = min((k for k, p in ref.items() if not p['topdown'] and p['tilted']), key=lambda k: ref[k]['wall'])

    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    ax.set_proj_type('persp', focal_length=0.6)
    # crate
    for cx, cy, cz, dx, dy, dz in WALLS:
        v, idx = cuboid((cx - dx / 2, cy - dy / 2, 0), (cx + dx / 2, cy + dy / 2, dz))
        ax.add_collection3d(Poly3DCollection([[v[i] for i in f] for f in idx], fc=WALL, ec=WALL, lw=0.4,
                                             alpha=0.10, zorder=1))
    v, idx = cuboid((0.32, -0.095, -0.004), (0.60, 0.295, 0.0))
    ax.add_collection3d(Poly3DCollection([[v[i] for i in f] for f in idx], fc='#efeae0', ec='none', alpha=1.0,
                                         zorder=0))
    # points
    cat = {'top': [], 'tilt': [], 'none': []}
    for p in pts.values():
        cat['top' if p['topdown'] else 'tilt' if p['tilted'] else 'none'].append(p)
    for k, col, mk in (('top', TOPDOWN, 'o'), ('tilt', TILTED, 'o'), ('none', NONE, 'x')):
        if cat[k]:
            a = np.array([[p['x'], p['y'], p['z']] for p in cat[k]])
            ax.scatter(a[:, 0], a[:, 1], a[:, 2], c=col, s=22, marker=mk, depthshade=False,
                       edgecolors='white' if mk == 'o' else None, linewidths=0.4, zorder=3)
    # example grippers
    for key in (middle, wall):
        p = pts[key]
        if p['topdown']:
            poses = [(p['topdown'], TOPDOWN, 0.22)]
        elif p['tilted']:
            poses = [(straight_down(p), BAD, 0.0), (p['tilted'], TILTED, 0.22)]
        else:
            poses = [(straight_down(p), BAD, 0.0)]
        for pose, col, alpha in poses:
            pc = Poly3DCollection(gripper_faces(pose, FINGER_CM), lw=0.9 if alpha == 0 else 0.5, zorder=4)
            pc.set_facecolor(matplotlib.colors.to_rgba(col, alpha))
            pc.set_edgecolor(matplotlib.colors.to_rgba(col, 0.9))
            if alpha == 0:
                pc.set_linestyle('--')
            ax.add_collection3d(pc)
        ax.scatter([p['x']], [p['y']], [p['z']], c='#ffd400', s=40, edgecolors=INK, linewidths=0.7,
                   depthshade=False, zorder=5)
    ax.set_xlim(0.30, 0.62)
    ax.set_ylim(-0.11, 0.31)
    ax.set_zlim(0.0, 0.32)
    ax.set_box_aspect((0.32, 0.42, 0.32))
    ax.set_axis_off()
    n = len(pts)
    label = 'stock fingers (0 cm)' if FINGER_CM == 0 else f'{FINGER_CM} cm finger extension'
    fig.text(0.03, 0.95, f'Crate reachability, {label}', fontsize=12, color=INK)
    fig.text(0.03, 0.91, f"top-down {len(cat['top'])}  ·  only by tilting {len(cat['tilt'])}  ·  "
             f"not reachable {len(cat['none'])}   (of {n} low grasp points)", fontsize=9, color=MUTED)
    handles = [Line2D([], [], marker='o', ls='', mfc=TOPDOWN, mec='white', ms=7, label='reachable top-down'),
               Line2D([], [], marker='o', ls='', mfc=TILTED, mec='white', ms=7, label='only by tilting'),
               Line2D([], [], marker='x', ls='', color=NONE, ms=7, label='not reachable'),
               Line2D([], [], color=BAD, lw=1.2, ls='--', label='top-down gripper (collides)')]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0, right=1, bottom=0.04, top=0.95)

    frames = 96
    def update(i):
        ax.view_init(elev=30 + 8 * np.sin(2 * np.pi * i / frames), azim=200 + 360 * i / frames)
        return []
    update(0)
    fig.savefig(os.path.join(OUT, f'reachability_3d_{FINGER_CM}cm.png'), dpi=150)
    FuncAnimation(fig, update, frames=frames).save(os.path.join(OUT, f'reachability_3d_{FINGER_CM}cm.gif'),
                                                   writer=PillowWriter(fps=12), dpi=90)
    print(f'wrote reachability_3d_{FINGER_CM}cm (middle {middle}, wall {wall})')


if __name__ == '__main__':
    main()

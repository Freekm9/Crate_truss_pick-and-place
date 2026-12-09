#!/usr/bin/env python3
"""Schematic of the blocked-start experiment: crate, robot base, capture pose arm,
candidate start TCP poses (find_blocked_starts.CANDIDATES) and the low grasp points.
Top view (x-y) and side view (x-z). Writes setup_blocked_starts.png/.pdf next to it."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from find_blocked_starts import CANDIDATES, CAPTURE  # noqa: E402

PANDA_DH = [(0, 0, 0.333), (0, -np.pi / 2, 0), (0, np.pi / 2, 0.316), (0.0825, np.pi / 2, 0),
            (-0.0825, -np.pi / 2, 0.384), (0, np.pi / 2, 0), (0.088, np.pi / 2, 0)]
FLANGE_Z, HAND_YAW, TCP_Z = 0.107, -np.pi / 4, 0.2034


def _dh(a, alpha, d, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def arm_points(q):
    T, pts = np.eye(4), [np.zeros(3)]
    for (a, alpha, d), th in zip(PANDA_DH, q):
        T = T @ _dh(a, alpha, d, th)
        pts.append(T[:3, 3].copy())
    T = T @ _dh(0, 0, FLANGE_Z, HAND_YAW)
    pts.append(T[:3, 3].copy())
    T = T @ _dh(0, 0, TCP_Z, 0)
    pts.append(T[:3, 3].copy())
    return np.array(pts)


# Crate from samla_crate.scene: (cx, cy, cz, dx, dy, dz)
WALLS = [(0.3275, 0.1000, 0.07, 0.015, 0.39, 0.14), (0.5925, 0.1000, 0.07, 0.015, 0.39, 0.14),
         (0.4600, -0.0875, 0.07, 0.25, 0.015, 0.14), (0.4600, 0.2875, 0.07, 0.25, 0.015, 0.14)]
RIM = 0.14
HAND_LEN, HAND_W, HAND_BOTTOM = 0.204, 0.063, 0.137  # hand body: length, width, bottom above TCP

INK, MUTED, WALL, GOAL, START, CAP = '#1f2328', '#6b6b6b', '#8a6d3b', '#1baf7a', '#d6455d', '#2a78d6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK})

pts = json.load(open('/root/Crate_truss_pick-and-place/experiments/hard_points/points_low_filtered.json'))['points']
P = np.array([[p['x'], p['y'], p['z']] for p in pts])
arm = arm_points(CAPTURE)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw=dict(width_ratios=[1, 1.15]))

# ---- top view
ax.add_patch(Circle((0, 0), 0.11, fc='#e6e6e6', ec=MUTED, lw=1))
ax.text(0, 0, 'robot\nbase', ha='center', va='center', fontsize=8, color=MUTED)
for cx, cy, _, dx, dy, _ in WALLS:
    ax.add_patch(Rectangle((cx - dx / 2, cy - dy / 2), dx, dy, fc=WALL, ec='none'))
ax.scatter(P[:, 0], P[:, 1], s=6, c=GOAL, alpha=0.5, lw=0, label=f'low grasp points ({len(P)})')
ax.plot(arm[:, 0], arm[:, 1], '-o', color=CAP, ms=3, lw=2, label='arm at capture pose (pre-grasp start now)')
for name, (x, y, z, yaw) in CANDIDATES.items():
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    u, v = np.array([c, s]) * HAND_LEN / 2, np.array([-s, c]) * HAND_W / 2
    corners = [np.array([x, y]) + a * u + b * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ax.add_patch(Polygon(corners, closed=True, fc=START, ec=START, alpha=0.18 if 'mid' in name else 0.35, lw=0.8))
    ax.plot(x, y, 'x' if 'mid' in name else 'o', color=START, ms=6)
    ax.annotate(name, (x, y), xytext=(6, -12 if 'mid' in name else 5), textcoords='offset points',
                fontsize=7.5, color=START)
# example: straight line from a start to a goal (projected), crossing the wall
g = P[np.argmin(np.hypot(P[:, 0] - 0.46, P[:, 1] - 0.10))]
x0, y0 = CANDIDATES['behind_low'][:2]
ax.annotate('', xy=(g[0], g[1]), xytext=(x0, y0),
            arrowprops=dict(arrowstyle='->', color=INK, ls='--', lw=1.2))
ax.set_aspect('equal')
ax.set_xlim(-0.15, 0.82)
ax.set_ylim(-0.32, 0.50)
ax.set_xlabel('x (m)  →  away from the robot')
ax.set_ylabel('y (m)')
ax.set_title('Top view', loc='left', color=INK)
ax.grid(color='#eeeeee', lw=0.6)
ax.legend(loc='upper left', fontsize=7.5, frameon=False)

# ---- side view (x-z)
bx.axhline(0, color=MUTED, lw=1)
bx.add_patch(Rectangle((-0.11, 0), 0.22, 0.333, fc='#e6e6e6', ec=MUTED, lw=1))
for cx, cy, cz, dx, dy, dz in WALLS[:2]:
    bx.add_patch(Rectangle((cx - dx / 2, 0), dx, dz, fc=WALL, ec='none'))
bx.add_patch(Rectangle((0.335, 0), 0.25, RIM, fc=WALL, alpha=0.12, ec='none'))
bx.axhline(RIM, xmin=0, xmax=1, color=WALL, lw=0.8, ls=':')
bx.text(0.80, RIM + 0.006, 'crate rim 14 cm', ha='right', fontsize=7.5, color=WALL)
bx.scatter(P[:, 0], P[:, 2], s=6, c=GOAL, alpha=0.5, lw=0, label='low grasp points')
bx.scatter(P[:, 0], P[:, 2] + 0.05, s=6, c=GOAL, alpha=0.15, lw=0, marker='s', label='pre-grasp (+5 cm)')
bx.plot(arm[:, 0], arm[:, 2], '-o', color=CAP, ms=3, lw=2, label='arm at capture pose')
for name, (x, y, z, yaw) in CANDIDATES.items():
    if name.startswith(('left', 'right')):
        continue  # they overlap the crate in this view; see the top view
    a = 0.35 if 'low' in name or name in ('behind_left', 'behind_right') else 0.18
    bx.add_patch(Rectangle((x - 0.009, z), 0.018, HAND_BOTTOM, fc=START, alpha=a, ec='none'))   # fingers
    bx.add_patch(Rectangle((x - HAND_W / 2, z + HAND_BOTTOM), HAND_W, TCP_Z - HAND_BOTTOM, fc=START, alpha=a,
                           ec=START, lw=0.6))  # hand body
    bx.plot(x, z, 'o', color=START, ms=4)
bx.annotate('behind_low', (0.68, 0.06), xytext=(10, -4), textcoords='offset points', fontsize=7.5, color=START)
bx.annotate('behind_mid', (0.68, 0.10), xytext=(10, 2), textcoords='offset points', fontsize=7.5, color=START)
bx.annotate('front_low', (0.25, 0.06), xytext=(-48, -4), textcoords='offset points', fontsize=7.5, color=START)
bx.annotate('', xy=(g[0], g[2] + 0.05), xytext=(0.68, 0.06),
            arrowprops=dict(arrowstyle='->', color=INK, ls='--', lw=1.2))
bx.text(0.64, 0.035, 'direct move goes through\nthe far wall (sketch)', fontsize=7, color=INK, ha='right', va='top')
bx.set_aspect('equal')
bx.set_xlim(-0.15, 0.85)
bx.set_ylim(-0.02, 0.75)
bx.set_xlabel('x (m)')
bx.set_ylabel('z (m)')
bx.set_title('Side view (left/right starts omitted, see top view)', loc='left', color=INK)
bx.grid(color='#eeeeee', lw=0.6)
bx.legend(loc='upper right', fontsize=7.5, frameon=False)

fig.suptitle('Blocked-start experiment: candidate start poses (red, hand pointing down) outside the crate',
             x=0.01, ha='left', color=INK)
fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(os.path.join(HERE, f'setup_blocked_starts.{ext}'), dpi=170)
print('ok')

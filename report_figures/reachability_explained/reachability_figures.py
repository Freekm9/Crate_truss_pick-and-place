#!/usr/bin/env python3
"""Three figures explaining grasp tilt and crate reachability (thesis drafts).

  fig1_tilt_definition   what the tilts are: two flat side views, every gripper with its
                         fingertips on the same grasp point
  fig2_why_tilt_helps    crate cross-section: 5 cm top-down (hand body below the rim, hits the
                         wall), 5 cm tilted 20 deg (clears), 10 cm top-down (clears)
  fig3_reachability_map  top view of the crate, every sampled low grasp point coloured by how
                         it is reachable, per finger extension (planner benchmark queries)

    python3 reachability_figures.py [OUT_DIR]
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
BENCH = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark/quality_low_filtered_{}cm/{}/queries.json'

# Geometry (m). Hand body 20.4 cm along the opening axis, 6.3 cm across, 6.6 cm tall below the
# flange; hand -> TCP 10.34 cm + finger extension, so the fingertips stick out 3.74 cm + extension
# below the hand body.
HAND_LEN, HAND_W, HAND_H = 0.204, 0.063, 0.066
TIP_BELOW_BODY = 0.0374
FINGER_W, OPEN = 0.016, 0.045         # finger width, pre-grasp opening (drawing)
RIM, WALL_T = 0.14, 0.015
INTERIOR_X = (0.335, 0.585)           # 25 cm side of the crate
INTERIOR_Y = (-0.08, 0.28)            # 36 cm side

INK, MUTED, GRID = '#1f2328', '#6b6b6b', '#e6e6e6'
WALL, STEM, FRUIT = '#8a6d3b', '#3f7d3a', '#c43c4f'
BAD, GOOD = '#d6455d', '#1baf7a'
TOPDOWN, TILTED, NONE = '#2a78d6', '#eb6834', '#9a9a96'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left',
                     'savefig.bbox': 'tight', 'savefig.dpi': 200})


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def gripper_parts(ext, width, opening, tilt_deg, tcp):
    """Polygons (2D, in a plane through the approach axis) of a gripper whose fingertips are at
    tcp, tilted tilt_deg about the axis normal to the plane (positive = top leans to +x).
    width: hand-body extent in this plane. Returns (body, [fingers], flange stub)."""
    R, t = rot(-tilt_deg), np.asarray(tcp)
    f_len = TIP_BELOW_BODY + ext

    def box(x0, x1, z0, z1):
        return [R @ np.array(p) + t for p in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
    body = box(-width / 2, width / 2, f_len, f_len + HAND_H)
    if opening:   # two fingers either side of the stem
        fingers = [box(-opening / 2 - FINGER_W, -opening / 2, 0.0, f_len),
                   box(opening / 2, opening / 2 + FINGER_W, 0.0, f_len)]
    else:         # seen along the closing axis: the fingers overlap
        fingers = [box(-FINGER_W / 2, FINGER_W / 2, 0.0, f_len)]
    flange = box(-0.035, 0.035, f_len + HAND_H, f_len + HAND_H + 0.035)
    return body, fingers, flange


def poly_hits_rect(poly, rect, n=40):
    """True when the polygon (convex, 4 corners) overlaps the axis-aligned rect (x0, x1, z0, z1)."""
    p = np.array(poly)
    a, b, c = p[0], p[1], p[3]
    s, u = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    pts = a + s[..., None] * (b - a) + u[..., None] * (c - a)
    x0, x1, z0, z1 = rect
    return bool(np.any((pts[..., 0] > x0) & (pts[..., 0] < x1) & (pts[..., 1] > z0) & (pts[..., 1] < z1)))


def draw_gripper(ax, parts, color, alpha=1.0, lw=1.0, fill=0.25):
    body, fingers, flange = parts
    for poly in [body, flange] + fingers:
        ax.add_patch(Polygon(poly, closed=True, fc=color, ec=color, alpha=alpha * fill, lw=0))
        ax.add_patch(Polygon(poly, closed=True, fc='none', ec=color, alpha=alpha, lw=lw))


# --------------------------------------------------------------------------------------------
# Figure 1: tilt definition
# --------------------------------------------------------------------------------------------
def fig1():
    ext = 0.10
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    tilts = [-40, -20, 0, 20, 40]
    shades = {0: 1.0, 20: 0.75, -20: 0.75, 40: 0.5, -40: 0.5}
    for ax, (title, width, opening, axis_note) in zip(axes, [
            ('(a) Tilt about the stem axis (view along the stem)', HAND_LEN, OPEN, 'stem\naxis'),
            ('(b) Tilt about the closing axis (view along the closing axis)', HAND_W, 0.0, 'closing\naxis')]):
        for t in sorted(tilts, key=abs, reverse=True):
            col = TOPDOWN if t == 0 else TILTED
            draw_gripper(ax, gripper_parts(ext, width, opening, t, (0, 0)), col, alpha=shades[t],
                         lw=1.6 if t == 0 else 0.9, fill=0.18 if t == 0 else 0.0)
            # angle label at the top of the hand
            top = rot(-t) @ np.array([0, TIP_BELOW_BODY + ext + HAND_H + 0.05])
            ax.text(top[0], top[1], f'{t:+d}°' if t else '0°  (top-down)', ha='center', va='bottom',
                    fontsize=8, color=col)
        if opening:   # stem seen end-on, between the fingers
            ax.add_patch(Circle((0, 0), 0.006, fc=STEM, ec='none', zorder=5))
        else:         # stem along x, the fingers close across it
            ax.plot([-0.12, 0.12], [0, 0], color=STEM, lw=3, solid_capstyle='round', zorder=5)
        ax.plot(0, 0, 'o', ms=5, mfc='#ffd400', mec=INK, mew=0.8, zorder=6)
        ax.annotate('grasp point', (0, 0), xytext=(0.07, -0.05), fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.7))
        ax.text(-0.235, -0.06, f'rotation axis = {axis_note.replace(chr(10), " ")},\nthrough the grasp point',
                fontsize=7.5, color=MUTED)
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlim(-0.24, 0.24)
        ax.set_ylim(-0.08, 0.36)
        ax.axis('off')
    fig.text(0.01, -0.02, 'Gripper to scale with 10 cm finger extension. The search tries tilts of ±20, ±40, '
             '±60 and ±80° and their combinations,\nsmallest first; in the crate experiments it picked ±20° '
             '(5 cm fingers) and ±40° (stock fingers), and almost never tilted with 10 cm fingers.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'fig1_tilt_definition')


# --------------------------------------------------------------------------------------------
# Figure 2: why tilting helps (crate cross-section along the 25 cm side)
# --------------------------------------------------------------------------------------------
def fig2():
    x0, x1 = 0.0, INTERIOR_X[1] - INTERIOR_X[0]       # interior 0 .. 0.25
    gp = (0.07, 0.047)                                 # grasp point: 7 cm from the wall, 4.7 cm high
    walls = [(x0 - WALL_T, x0, 0, RIM), (x1, x1 + WALL_T, 0, RIM)]
    cases = [('(a) 5 cm fingers, top-down', 0.05, 0), ('(b) 5 cm fingers, tilted 20°', 0.05, 20),
             ('(c) 10 cm fingers, top-down', 0.10, 0)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    for ax, (title, ext, tilt) in zip(axes, cases):
        parts = gripper_parts(ext, HAND_LEN, OPEN, tilt, gp)
        body = parts[0]
        hits = any(poly_hits_rect(p, w) for p in [parts[0]] + parts[1] for w in walls) or \
            any(poly_hits_rect(p, (x0 - 1, x1 + 1, -1, 0)) for p in [parts[0]] + parts[1])
        col = BAD if hits else GOOD
        # crate
        ax.add_patch(Rectangle((x0 - 0.05, -0.012), x1 - x0 + 0.1, 0.012, fc=GRID, ec='none'))
        for (a, b, c, d) in walls:
            ax.add_patch(Rectangle((a, c), b - a, d - c, fc=WALL, ec='none'))
        ax.axhline(RIM, color=WALL, lw=0.8, ls=':')
        ax.text(x1 + WALL_T + 0.004, RIM + 0.004, 'rim 14 cm', fontsize=7, color=WALL, va='bottom')
        # trusses on the floor
        draw_gripper(ax, parts, col, lw=1.2, fill=0.22)
        lowest = min(p[1] for p in body)
        if not tilt:
            ax.plot([gp[0] - 0.13, gp[0] + 0.13], [lowest, lowest], color=col, lw=0.7, ls='--')
            above = lowest > RIM
            ax.text(gp[0] + 0.135, lowest + (0.006 if above else -0.006), f'hand body\nat {100 * lowest:.1f} cm',
                    fontsize=7, color=col, va='bottom' if above else 'top')
        if hits:
            ax.text(x0 - WALL_T - 0.004, RIM - 0.01, 'collides\nwith wall', fontsize=8, color=BAD,
                    ha='right', va='top', fontweight='bold')
        else:
            ax.text(0.5, 0.97, 'clears the crate', transform=ax.transAxes, fontsize=8, color=GOOD,
                    ha='center', va='top', fontweight='bold')
        ax.plot(*gp, 'o', ms=5, mfc='#ffd400', mec=INK, mew=0.8, zorder=6)
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlim(-0.11, 0.33)
        ax.set_ylim(-0.015, 0.40)
        ax.set_xticks([0, 0.1, 0.2])
        ax.set_xticklabels(['0', '10', '20'])
        ax.set_yticks([0, 0.1, 0.2, 0.3])
        ax.set_yticklabels(['0', '10', '20', '30'])
        ax.set_xlabel('distance from wall (cm)')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('height above crate floor (cm)')
    fig.text(0.01, -0.06, 'Cross-section through the gripper\'s opening axis (the 20.4 cm long side of the '
             'hand), crate 25 cm wide, grasp point 4.7 cm above the floor (median of the low trusses)\nand '
             '7 cm from the wall. With 5 cm fingers the hand body ends up below the rim, and its half-length (10.2 cm) '
             'is more than the distance to the wall; tilting lifts\nthe end near the wall over the rim. With 10 cm fingers the hand '
             'body stays above the rim, so top-down already works and tilting adds nothing. Schematic: hand '
             'drawn as boxes.', fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, 'fig2_why_tilt_helps')


# --------------------------------------------------------------------------------------------
# Figure 3: reachability map
# --------------------------------------------------------------------------------------------
def load_points(finger_cm):
    pts = {}
    for s in ('typical', 'edge', 'return'):
        path = BENCH.format(finger_cm, s)
        if not os.path.exists(path):
            continue
        for q in json.load(open(path))['queries']:
            if q['move'] != 'pre_grasp' or q['method'] not in ('topdown', 'tilted'):
                continue
            p = pts.setdefault(q['point_id'], dict(x=q['x'], y=q['y'], topdown=False, tilted=False))
            p[q['method']] |= bool(q['reachable'])
    return list(pts.values())


def fig3(note=True, out_name='fig3_reachability_map'):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), sharey=True)
    for ax, fc in zip(axes, (0, 5, 10)):
        pts = load_points(fc)
        cats = {'top-down': [p for p in pts if p['topdown']],
                'only by tilting': [p for p in pts if not p['topdown'] and p['tilted']],
                'unreachable': [p for p in pts if not p['topdown'] and not p['tilted']]}
        ax.add_patch(Rectangle((INTERIOR_Y[0], INTERIOR_X[0]), INTERIOR_Y[1] - INTERIOR_Y[0],
                               INTERIOR_X[1] - INTERIOR_X[0], fc='#faf8f4', ec=WALL, lw=3))
        for name, col, mk in (('top-down', TOPDOWN, 'o'), ('only by tilting', TILTED, 'o'),
                              ('unreachable', NONE, 'x')):
            c = cats[name]
            if c:
                ax.scatter([p['y'] for p in c], [p['x'] for p in c], s=16, c=col, marker=mk,
                           lw=1.0 if mk == 'x' else 0.4, edgecolors='white' if mk == 'o' else None, zorder=3)
        n = len(pts)
        ax.set_title(f'{fc} cm fingers' if fc else 'stock fingers (0 cm)')
        ax.text(0.5, -0.12, f"top-down {len(cats['top-down'])}  ·  tilting adds {len(cats['only by tilting'])}"
                f"  ·  unreachable {len(cats['unreachable'])}   (of {n})", transform=ax.transAxes,
                ha='center', fontsize=8, color=INK)
        ax.set_aspect('equal')
        ax.set_xlim(INTERIOR_Y[1] + 0.02, INTERIOR_Y[0] - 0.02)   # robot's left on the left
        ax.set_ylim(INTERIOR_X[0] - 0.02, INTERIOR_X[1] + 0.02)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].annotate('robot side', xy=(0.5, -0.03), xycoords='axes fraction', ha='center', fontsize=7.5,
                     color=MUTED)
    handles = [Line2D([], [], marker='o', ls='', mfc=TOPDOWN, mec='white', ms=6, label='reachable top-down'),
               Line2D([], [], marker='o', ls='', mfc=TILTED, mec='white', ms=6, label='reachable only by tilting'),
               Line2D([], [], marker='x', ls='', color=NONE, ms=6, label='not reachable')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    if note:
        fig.text(0.01, -0.04, 'Top view of the crate interior (36 × 25 cm). Each dot is a sampled stem grasp point of '
             'the low trusses (3.8–6.2 cm above the floor), from the planner benchmark\'s typical, wall-band '
             'and return sets;\na point counts as reachable when the whole pick sequence (pre-grasp, grasp, '
             'lift) has a collision-free IK solution. The same 179 points in every panel. Most of these trusses lie '
             'along the walls (130 of 179 within 6 cm),\nwhich is why short fingers need the tilt so often; '
             'points 8 cm or more from every wall are reachable top-down even with 5 cm fingers (22 of 22).', fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, out_name)


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'{name}.{ext}'))
    plt.close(fig)
    print('wrote', name)


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
    fig3(note=False, out_name='fig3_reachability_map_paper')   # caption goes in LaTeX

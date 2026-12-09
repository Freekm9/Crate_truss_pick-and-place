"""Email version of blocked_vs_free: only the two 3D panels, minimal text.
Same example goal as blocked_vs_free.py (start above the crate vs low behind it)."""
import glob, gzip, json, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = '/root/Crate_truss_pick-and-place/report_figures/blocked_vs_free'
sys.path.insert(0, HERE)
from fk import fk

PB = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark'
TCP = 0.2034  # 10 cm fingers
PL = {'RRTConnect': ('RRT-Connect', '#2a78d6'), 'BiTRRT': ('BiTRRT', '#eb6834'),
      'RRTstar@5': ('RRT*', '#1baf7a'), 'chomp': ('CHOMP', '#eda100')}
INK, MUTED, GRID, CRATE = '#1f1f1d', '#6b6a63', '#d9d8d2', '#8b7a5e'
CR = dict(x=(0.335, 0.585), y=(-0.08, 0.28), z=(0.005, 0.14))
BLOCKED, FREE = 'pre_grasp:1daa06429686', 'pre_grasp:48de04fc6a20'  # same grasp point, two starts


def read_paths(pattern, key):
    out = []
    for f in glob.glob(pattern):
        try:
            for line in gzip.open(f, 'rt'):
                try:
                    d = json.loads(line)
                except ValueError:
                    break  # file still being written
                if d['plan_key'] == key and d['goal_type'] == 'nearest_ik' and d['simplify'] and d['planner'] in PL:
                    out.append(d)
        except (EOFError, OSError):
            pass
    return out


pf = read_paths(f'{PB}/quality_low_filtered_10cm/typical/paths_*.jsonl.gz', FREE)
pb = read_paths(f'{PB}/blocked_10cm/blocked/paths_*.jsonl.gz', BLOCKED)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK})
fig = plt.figure(figsize=(11, 5.4), facecolor='white')
axes = [fig.add_axes([-0.02, 0.10, 0.52, 0.80], projection='3d'),
        fig.add_axes([0.48, 0.10, 0.52, 0.80], projection='3d')]


def panel(ax, paths, title, start_lbl, soff, goff):
    (x0, x1), (y0, y1), (z0, z1) = CR['x'], CR['y'], CR['z']
    for zz in (z0, z1):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], zz, color=CRATE, lw=1.3)
    for xx, yy in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
        ax.plot([xx, xx], [yy, yy], [z0, z1], color=CRATE, lw=1.3)
    for d in sorted(paths, key=lambda d: d['planner']):
        t = np.array(d['tcp'])
        ax.plot(t[:, 0], t[:, 1], t[:, 2], color=PL[d['planner']][1], lw=1.8, alpha=0.85)
    q = np.array(paths[0]['waypoints'])
    line = np.array([fk(q[0] + (q[-1] - q[0]) * u, TCP) for u in np.linspace(0, 1, 60)])
    ax.plot(line[:, 0], line[:, 1], line[:, 2], color=INK, lw=2.4, ls=(0, (3, 2)), zorder=10)
    t0, t1 = np.array(paths[0]['tcp'][0]), np.array(paths[0]['tcp'][-1])
    ax.scatter(*t0, s=70, color='white', edgecolor=INK, lw=1.6, depthshade=False, zorder=11)
    ax.scatter(*t1, s=80, color='#ffd400', edgecolor=INK, lw=1.3, depthshade=False, zorder=11)
    ax.text(*(t0 + np.array(soff)), start_lbl, fontsize=10, ha='center')
    ax.text(*(t1 + np.array(goff)), 'goal', fontsize=10, ha='center')
    ax.set_xlim(0.25, 0.75); ax.set_ylim(-0.2, 0.4); ax.set_zlim(0, 0.75)
    ax.set_box_aspect((0.5, 0.6, 0.75))
    ax.view_init(elev=22, azim=-60)
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.tick_params(length=0)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor('#f6f5f1'); a.pane.set_edgecolor(GRID); a._axinfo['grid']['color'] = GRID
        a.line.set_color(GRID)
        a._axinfo['tick']['inward_factor'] = 0; a._axinfo['tick']['outward_factor'] = 0
    ax.set_title(title, fontsize=13, fontweight='bold', pad=-4)


panel(axes[0], pf, 'Shortest joint-space path free:\nall planners take the same path', 'start', (0, 0, 0.04), (0, 0, -0.06))
panel(axes[1], pb, 'Shortest joint-space path blocked:\nevery plan takes a different detour', 'start', (0.07, 0, -0.04), (-0.05, 0, 0.03))

h = [plt.Line2D([], [], color=c, lw=2.2) for _, c in PL.values()] + \
    [plt.Line2D([], [], color=INK, lw=2.4, ls=(0, (3, 2)))]
l = [n for n, _ in PL.values()] + ['shortest joint-space path']
fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.0))
for ext in ('png', 'pdf'):
    fig.savefig(f'{HERE}/blocked_vs_free_email.{ext}', dpi=170)
print('saved', len(pf), 'free plans,', len(pb), 'blocked plans')

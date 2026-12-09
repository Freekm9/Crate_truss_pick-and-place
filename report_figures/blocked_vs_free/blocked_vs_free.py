"""Email figure: planners give the same path while the shortest joint-space path is free, and
diverge once it is blocked. (a)/(b) one grasp goal, start above the crate vs start low
behind it; (c) per-goal spread of TCP path length over all planners and repeats."""
import glob, gzip, json, pickle, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/root/Crate_truss_pick-and-place/report_figures/blocked_vs_free')
from fk import fk

PB = '/root/Crate_truss_pick-and-place/experiments/planner_benchmark'
SP = '/root/Crate_truss_pick-and-place/report_figures/blocked_vs_free'
TCP = 0.2034  # 10 cm fingers
PL = {'RRTConnect': ('RRT-Connect', '#2a78d6'), 'BiTRRT': ('BiTRRT', '#eb6834'),
      'RRTstar@5': ('RRT* (5 s)', '#1baf7a'), 'chomp': ('CHOMP', '#eda100')}
INK, MUTED, GRID, CRATE = '#1f1f1d', '#6b6a63', '#d9d8d2', '#8b7a5e'
CR = dict(x=(0.335, 0.585), y=(-0.08, 0.28), z=(0.005, 0.14))


def read_paths(pattern, keys):
    out = {}
    for f in glob.glob(pattern):
        try:
            for line in gzip.open(f, 'rt'):
                try:
                    d = json.loads(line)
                except ValueError:
                    break  # file still being written
                if d['plan_key'] in keys and d['goal_type'] == 'nearest_ik' and d['simplify']:
                    out.setdefault(d['plan_key'], []).append(d)
        except (EOFError, OSError):
            pass
    return out


# --- data -----------------------------------------------------------------
b = pd.read_csv(f'{PB}/blocked_10cm/blocked/results_20261110_090941.csv')  # main (simplified) stage
f = pd.concat([pd.read_csv(x) for x in glob.glob(f'{PB}/quality_low_filtered_10cm/typical/results_*.csv')])
f = f[(f.goal_type == 'nearest_ik') & (f.move == 'pre_grasp')]
samp = ['RRTConnect', 'BiTRRT', 'RRTstar@5']
ok = b[(b.success == 1) & b.planner.isin(samp)].drop_duplicates(['plan_key', 'planner', 'repeat'])
g = ok.groupby(['start_name', 'plan_key', 'point_id', 'method']).ee_path_length_m.agg(['min', 'max', 'size']).reset_index()
g = g.merge(f[['point_id', 'method', 'plan_key']].drop_duplicates(), on=['point_id', 'method'], suffixes=('', '_free'))
# example: start low behind the crate, every sampler succeeds 5x, no extreme outlier, clear spread
c = g[(g.start_name == 'behind_low') & (g['size'] >= 13) & (g['max'] < 1.6)].copy()
c['sp'] = c['max'] / c['min']
ex = c[c.plan_key == 'pre_grasp:1daa06429686'].iloc[0]  # same example as the email version
print('example', ex.to_dict())

pb = read_paths(f'{PB}/blocked_10cm/blocked/paths_*.jsonl.gz', {ex.plan_key})[ex.plan_key]
pf = read_paths(f'{PB}/quality_low_filtered_10cm/typical/paths_*.jsonl.gz', {ex.plan_key_free})[ex.plan_key_free]

# per-goal spread: free = earlier runs (line free), blocked = this run
s = pd.read_pickle(f'{SP}/s.pkl')
s = s[s.planner.isin(samp + ['chomp']) & (s.success == 1)]
fs = s[s.line_free == 1].groupby(['run', 'set', 'query_id']).ee_path_length_m.agg(lambda x: x.max() / x.min())
okc = b[(b.success == 1) & b.planner.isin(samp + ['chomp'])].drop_duplicates(['plan_key', 'planner', 'repeat'])
bs = okc.groupby('plan_key').ee_path_length_m.agg(lambda x: x.max() / x.min())
succ = b.drop_duplicates(['plan_key', 'planner', 'repeat']).groupby('planner').success.mean()
fsucc = s  # unused

# --- figure ---------------------------------------------------------------
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK,
                     'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED})
fig = plt.figure(figsize=(15, 5.6), facecolor='white')
axes = [fig.add_axes([0.0, 0.11, 0.34, 0.78], projection='3d'),
        fig.add_axes([0.31, 0.11, 0.34, 0.78], projection='3d'),
        fig.add_axes([0.71, 0.42, 0.27, 0.40])]


def crate(ax):
    (x0, x1), (y0, y1), (z0, z1) = CR['x'], CR['y'], CR['z']
    for zz in (z0, z1):
        ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], zz, color=CRATE, lw=1.2)
    for xx, yy in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
        ax.plot([xx, xx], [yy, yy], [z0, z1], color=CRATE, lw=1.2)


def panel(ax, paths, title, note, start_lbl, soff=(0, 0, 0.035), goff=(0, 0, -0.05)):
    crate(ax)
    first = {}
    for d in sorted(paths, key=lambda d: d['planner']):
        if d['planner'] not in PL:
            continue
        name, col = PL[d['planner']]
        t = np.array(d['tcp'])
        ax.plot(t[:, 0], t[:, 1], t[:, 2], color=col, lw=1.6, alpha=0.85,
                label=name if d['planner'] not in first else None)
        first[d['planner']] = True
    q = np.array(paths[0]['waypoints'])
    line = np.array([fk(q[0] + (q[-1] - q[0]) * u, TCP) for u in np.linspace(0, 1, 60)])
    ax.plot(line[:, 0], line[:, 1], line[:, 2], color=INK, lw=2.2, ls=(0, (3, 2)), label='shortest joint-space path (PTP)', zorder=10)
    t0, t1 = np.array(paths[0]['tcp'][0]), np.array(paths[0]['tcp'][-1])
    ax.scatter(*t0, s=60, color='white', edgecolor=INK, lw=1.5, zorder=5, depthshade=False)
    ax.scatter(*t1, s=70, color='#ffd400', edgecolor=INK, lw=1.2, zorder=5, depthshade=False)
    ax.text(*(t0 + np.array(soff)), start_lbl, fontsize=9, color=INK, ha='center')
    ax.text(*(t1 + np.array(goff)), 'pre-grasp\ngoal', fontsize=9, color=INK, ha='center')
    ax.set_xlim(0.25, 0.75); ax.set_ylim(-0.2, 0.4); ax.set_zlim(0, 0.75)
    ax.set_box_aspect((0.5, 0.6, 0.75))
    ax.view_init(elev=22, azim=-60)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor('#f6f5f1'); a.pane.set_edgecolor(GRID); a._axinfo['grid']['color'] = GRID
    ax.set_xlabel('x (m)', labelpad=2); ax.set_ylabel('y (m)', labelpad=2); ax.set_zlabel('z (m)', labelpad=2)
    ax.tick_params(labelsize=8, pad=0)
    ax.set_title(title, fontsize=12, loc='left', pad=0, color=INK, fontweight='bold')
    ax.text2D(0.02, 0.93, note, transform=ax.transAxes, fontsize=9, color=MUTED, va='top')
    return ax


nf = sum(d['planner'] in PL for d in pf)
nb = sum(d['planner'] in PL for d in pb)
panel(axes[0], pf, '(a) Start above the crate: shortest path free',
      f'{nf} plans (4 planners x 5 repeats)\nall on the shortest joint-space path', 'start\n(capture)')
panel(axes[1], pb, '(b) Start low behind the crate: shortest path blocked',
      f'{nb} plans; the shortest joint-space path hits the crate,\nPTP and CHOMP find no plan, the samplers detour', 'start\n(behind, low)', soff=(0.09, 0, -0.03), goff=(-0.07, 0, 0.03))
h, l = axes[1].get_legend_handles_labels()
if 'CHOMP' not in l:
    h.append(plt.Line2D([], [], color=PL['chomp'][1], lw=1.6)); l.append('CHOMP')
fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(0.34, -0.01))

ax = axes[2]
rng = np.random.default_rng(0)
for i, (vals, lbl, col) in enumerate([(fs.values, 'free', '#2a78d6'),
                                       (bs.values, 'line blocked\n(start outside crate)', '#eb6834')]):
    y = i + rng.uniform(-0.18, 0.18, len(vals))
    ax.scatter(vals, y, s=9, color=col, alpha=0.35 if i == 0 else 0.6, lw=0)
    med = np.median(vals)
    ax.plot([med, med], [i - 0.3, i + 0.3], color=INK, lw=2)
    ax.text(med * 1.08 if i else 1.12, i + 0.33, f'median {med:.2f}x  ({len(vals):,} goals)', fontsize=9, color=INK, va='bottom')
ax.set_xscale('log')
ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(['1x', '2x', '5x', '10x', '20x'])
ax.set_yticks([0, 1]); ax.set_yticklabels(['shortest path free\n(start above crate)', 'shortest path blocked\n(start outside crate)'], color=INK)
ax.set_ylim(-0.5, 1.75)
ax.set_xlabel('longest / shortest TCP path to the same goal\n(all samplers + CHOMP, 5 repeats each)')
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
ax.spines['left'].set_color(GRID); ax.spines['bottom'].set_color(GRID)
ax.grid(axis='x', color=GRID, lw=0.6)
ax.set_title('(c) Do the planners agree?', fontsize=12, loc='left', color=INK, fontweight='bold')
sr = '\n'.join('   ' + f"{PL[k][0] if k in PL else 'PTP'}: {succ[k]*100:.0f}%" for k in ['RRTConnect', 'BiTRRT', 'RRTstar@5', 'chomp', 'pilz_ptp'] if k in succ)
ax.text(0, -0.32, f'Success with the shortest path blocked:\n{sr}\n'
        'Shortest path free (earlier runs, 0/5/10 cm fingers,\nstart above the crate): every sampler and CHOMP\n100%, identical paths.',
        transform=ax.transAxes, fontsize=9, color=MUTED, va='top')

fig.suptitle('The planners only differ when the shortest path in joint space is blocked',
             x=0.02, y=0.985, ha='left', fontsize=14, fontweight='bold', color=INK)
fig.text(0.02, 0.925, 'Simulation, low trusses in the crate; (a), (b) and the blocked row in (c): 10 cm fingers. TCP paths after post-processing (OMPL simplify). '
         f'Blocked starts: {b.plan_key.nunique()} goals from 9 starts outside the crate.',
         fontsize=9.5, color=MUTED)
out = f'{SP}/blocked_vs_free'
fig.savefig(out + '.png', dpi=170)
fig.savefig(out + '.pdf')
print('saved', out)

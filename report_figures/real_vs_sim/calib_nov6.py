"""Side-camera pose for the 6 Nov planner runs, from hand-picked image points: crate rim corners, and the fingertips
(TCP, from the measured joints through the FK) in frames spread over the workspace. Same intrinsics as calib.py.
Writes camera_nov6.json; overlay check image to argv[1]. Without POINTS filled in it only exports the picking frames."""
import json, sys, cv2, numpy as np
from e4data import *
sync = json.load(open('sync.json')); R_ = planner_runs(); ALL = {v: r for d in R_.values() for v, r in d['clips'].items()}
def q_at(vid, t):
    recs, ms = ALL[vid], sync[vid]['moves']; last = None
    for r, m in zip(recs, ms):
        tt, q = executed_q(r)
        if t < m['off']: break
        last = np.array([np.interp(t-m['off'], tt, q[:, j]) for j in range(7)])
    if last is None:
        tt, q = executed_q(recs[0]); last = q[0]
    return last
def frame(v, t):
    c = cv2.VideoCapture(os.path.join(VIDEOS, v)); c.set(1, int(t*30)); ok, f = c.read(); c.release(); return f
FX = 612.0; K = np.array([[FX, 0, 320], [0, FX, 240], [0, 0, 1.]])
GR = '20261106_142009_pilz_industrial_motion_planner_grasp_side.mp4'
DR = sorted(v for v in ALL if 'drop_off' in v and v.startswith('20261106_14'))[3]
def settled(v, move, frac=1.0):
    m = next(x for x in sync[v]['moves'] if x['movement'] == move); return min(m['off']+m['T']*frac+.15, sync[v]['dur']-.1)  # the clip may end as the move does
FRAMES = [('a', GR, 'grasp_pre_grasp'), ('b', GR, 'grasp_descent'), ('c', GR, 'grasp_lift'), ('d', DR, 'go_to_place_above'), ('e', DR, 'go_to_place')]
POINTS = json.load(open('calib_nov6_points.json')) if os.path.exists('calib_nov6_points.json') else None
if not POINTS:
    out = sys.argv[1]
    for n, v, mv in FRAMES:
        t = settled(v, mv); f = frame(v, t); F = cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        for x in range(0, 640, 20):
            cv2.line(F, (x*2, 0), (x*2, 960), (0, 255, 255) if x % 40 == 0 else (120, 120, 0), 1)
            if x % 40 == 0: cv2.putText(F, str(x), (x*2+2, 12), 0, .42, (255, 255, 255), 1)
        for y in range(0, 480, 20):
            cv2.line(F, (0, y*2), (1280, y*2), (0, 255, 255) if y % 40 == 0 else (120, 120, 0), 1)
            if y % 40 == 0: cv2.putText(F, str(y), (2, y*2+12), 0, .42, (255, 255, 255), 1)
        cv2.imwrite(out % n, F, [cv2.IMWRITE_JPEG_QUALITY, 80]); print(n, v, mv, 't', round(t, 2), 'tcp', fk(q_at(v, t))[2][:3, 3].round(3))
    sys.exit()
obj = []; img = []
for k, xyz in {'rim_far_near': [.585, .28, .14], 'rim_robot_near': [.335, .28, .14], 'rim_far_back': [.585, -.08, .14], 'rim_robot_back': [.335, -.08, .14], 'base': [0, 0, 0]}.items():
    if k in POINTS: obj.append(xyz); img.append(POINTS[k])
for n, v, mv in FRAMES:
    if n in POINTS:
        t = settled(v, mv); obj.append(fk(q_at(v, t))[2][:3, 3].tolist()); img.append(POINTS[n])
obj = np.array(obj, float); img = np.array(img, float)
ok, rv, tv = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, rv, tv)
pr = cv2.projectPoints(obj, rv, tv, K, None)[0][:, 0]
print('residual px', np.round(np.linalg.norm(pr-img, axis=1), 1), 'rms %.1f' % np.sqrt(((pr-img)**2).sum(1).mean()))
R, _ = cv2.Rodrigues(rv); cam = (-R.T @ tv).ravel(); fwd = R.T @ np.array([0, 0, 1.]); up = R.T @ np.array([0, -1., 0])
print('camera at', cam.round(3), 'forward', fwd.round(3), 'up', up.round(3))
json.dump(dict(pos=cam.tolist(), forward=fwd.tolist(), up=up.tolist(), fx=FX, w=640, h=480), open('camera_nov6.json', 'w'), indent=1)
# Overlay check on other crates than the one picked from
tiles = []
for run in (102, 103, 106, 107):
    vs = [v for v in sorted(R_[run]['clips'])]; g = [v for v in vs if any(r['movement'] == 'grasp_pre_grasp' for r in ALL[v])][4]; dr = [v for v in vs if 'drop_off' in v][4]
    for v, mv, fr_ in ((g, 'grasp_pre_grasp', .6), (g, 'grasp_lift', .7), (dr, 'go_to_place_above', .5)):
        m = next(x for x in sync[v]['moves'] if x['movement'] == mv); t = m['off']+m['T']*fr_; f = frame(v, t); p, h, tcp = fk(q_at(v, t))
        ip = cv2.projectPoints(np.vstack([p, tcp[:3, 3]]), rv, tv, K, None)[0][:, 0].astype(int)
        for i in range(len(ip)-1): cv2.line(f, tuple(ip[i]), tuple(ip[i+1]), (0, 255, 0), 2)
        cv2.circle(f, tuple(ip[-1]), 5, (0, 0, 255), 2); cv2.putText(f, '%d %s' % (run, mv), (6, 470), 0, .45, (255, 255, 0), 1); tiles.append(cv2.resize(f, (400, 300)))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, 12, 3)]), [cv2.IMWRITE_JPEG_QUALITY, 85])

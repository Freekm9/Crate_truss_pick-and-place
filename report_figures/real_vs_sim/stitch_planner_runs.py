"""Full crate-emptying video per planner run of 6 Nov: the side clips of the run, one after the other (only the robot's
moves, no waiting). Writes experiments/planning_metrics/videos_full_runs/crateN_*.mp4 (mp4v), an H.264 copy for the page
(site/clips/crateN.mp4) and stitch.json with where each clip starts. argv[1] = compiled h264_transcode."""
import json, os, re, subprocess, sys, datetime as D
import cv2
from e4data import *
OUT = os.path.join(EXP, 'planning_metrics', 'videos_full_runs'); os.makedirs(OUT, exist_ok=True); os.makedirs('site/clips', exist_ok=True)
index = {}
for run, d in planner_runs().items():
    me = d['meta']; start = D.datetime.strptime(me['start'], '%Y-%m-%d %H:%M:%S')
    name = 'crate%d_%s_%s_side.mp4' % (me['crate'], re.sub(r'[^a-z0-9]+', '', me['planner'].lower()), start.strftime('%Y%m%d_%H%M')); path = os.path.join(OUT, name)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (640, 480)); assert w.isOpened()
    n = 0; starts = {}
    for vid in sorted(d['clips']):
        v = cv2.VideoCapture(os.path.join(VIDEOS, vid)); starts[vid] = n
        while True:
            ok, fr = v.read()
            if not ok: break
            w.write(fr); n += 1
        v.release()
    w.release()
    page = 'site/clips/crate%d.mp4' % me['crate']
    subprocess.run([sys.argv[1], path, page, '640', '28'], check=True, capture_output=True)
    if os.path.getsize(page) > 14.5e6:  # the page's host takes at most 15 MB per video
        subprocess.run([sys.argv[1], path, page, '640', '31'], check=True, capture_output=True)
    c = cv2.VideoCapture(page); m = int(c.get(7)); c.release()
    index[str(run)] = dict(file='crate%d.mp4' % me['crate'], full=name, frames=n, page_frames=m, start={k: v/30.0 for k, v in starts.items()})
    print(name, len(starts), 'clips', n, 'frames', '%.0f s' % (n/30), 'page copy', m, 'frames', '%.1f MB' % (os.path.getsize(page)/1e6), flush=True)
    json.dump(index, open('stitch.json', 'w'), indent=0)

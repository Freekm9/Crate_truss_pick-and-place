"""Does a simple hand-body-vs-crate geometry explain which top-down grasps are feasible?"""
import json, sys, numpy as np
X0, X1, Y0, Y1, FLOOR, RIM = 0.335, 0.585, -0.08, 0.28, 0.005, 0.14
HX, HY0, HY1, HZ = 0.0316, -0.104, 0.1004, 0.066   # hand.stl bounds in the hand frame
def predict(q, tcp, margin=0.0):
    bottom = q["z"] + tcp - HZ
    if bottom >= RIM: return True, bottom, "above rim"
    a = np.radians(q["yaw_deg"]); ex = np.array([np.cos(a), np.sin(a)]); ey = np.array([np.sin(a), -np.cos(a)])
    c = np.array([q["x"], q["y"]])
    corners = [c + sx * HX * ex + sy * ey for sx in (-1, 1) for sy in (HY0, HY1)]
    inside = all(X0 + margin <= p[0] <= X1 - margin and Y0 + margin <= p[1] <= Y1 - margin for p in corners)
    return inside, bottom, "fits inside" if inside else "hits wall"
for path in sys.argv[1:]:
    d = json.load(open(path)); tcp = d["meta"]["hand_tcp_offset_m"]
    qs = [q for q in d["queries"] if q["method"] == "topdown" and q["move"] == "pre_grasp"]
    tab = {}
    for q in qs:
        p, bottom, why = predict(q, tcp)
        tab.setdefault((why, q["reachable"]), []).append(bottom)
    print(f"{path.split('/')[-3]}/{path.split('/')[-2]}  finger {tcp-0.1034:.2f} m  n={len(qs)}  "
          f"actual reachable {sum(q['reachable'] for q in qs)}  hand bottom median {np.median([q['z']+tcp-HZ for q in qs]):.3f} m (rim {RIM})")
    for (why, ok), b in sorted(tab.items()): print(f"   predicted {why:12s} actual {'OK  ' if ok else 'FAIL'} {len(b):4d}")

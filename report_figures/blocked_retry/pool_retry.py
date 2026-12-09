import json, glob, sys, itertools
import numpy as np
base = sys.argv[1]
idx = json.load(open(base + '/data/index.json'))
tcpz = idx['fingers']['blk10']['tcp_z']
DH = [[0,0,0.333],[0,-np.pi/2,0],[0,np.pi/2,0.316],[0.0825,np.pi/2,0],[-0.0825,-np.pi/2,0.384],[0,np.pi/2,0],[0.088,np.pi/2,0]]
def dh(a,al,d,th):
    ca,sa,ct,st=np.cos(al),np.sin(al),np.cos(th),np.sin(th)
    return np.array([[ct,-st,0,a],[st*ca,ct*ca,-sa,-d*sa],[st*sa,ct*sa,ca,d*ca],[0,0,0,1]])
def tcp(q):
    T=np.eye(4)
    for i in range(7): T=T@dh(*DH[i],q[i])
    T=T@dh(0,0,0.107,-np.pi/4)@dh(0,0,tcpz,0)
    return T[:3,3]
def decode(e):
    q=np.cumsum(np.array(e['q'],float).reshape(-1,7),axis=0)/1000
    return q
def tcp_path(e):
    q=decode(e)
    # interpolate joint path in steps <=0.01 rad
    pts=[q[0]]
    for a,b in zip(q[:-1],q[1:]):
        n=max(1,int(np.ceil(np.abs(b-a).max()/0.01)))
        for k in range(1,n+1): pts.append(a+(b-a)*k/n)
    P=np.array([tcp(x) for x in pts])
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    u=np.linspace(0,s[-1],50)
    return np.stack([np.interp(u,s,P[:,i]) for i in range(3)],1)
PL=['RRTConnect','BiTRRT','RRTConnect·retry1.5','BiTRRT·retry1.5','RRTConnect·retry1.3','BiTRRT·retry1.3','RRTstar@5','chomp']
R={p:dict(ok=0,n=0,m=[],spread=[]) for p in PL}
for f in sorted(glob.glob(base+'/data/fblk10_*.json')):
    for key,e in json.load(open(f)).items():
        for p in PL:
            if p not in e: continue
            ent=e[p]; R[p]['ok']+=len(ent['paths']); R[p]['n']+=len(ent['paths'])+len(ent['fail'])
            R[p]['m']+= [x['m'] for x in ent['paths']]
            if len(ent['paths'])>=2 and p in ('RRTConnect','BiTRRT','BiTRRT·retry1.3','BiTRRT·retry1.5','RRTConnect·retry1.3','RRTConnect·retry1.5'):
                T=[tcp_path(x) for x in ent['paths']]
                R[p]['spread'].append(np.mean([np.linalg.norm(a-b,axis=1).mean() for a,b in itertools.combinations(T,2)]))
def q(v,p): return np.percentile(v,p) if len(v) else float('nan')
for p in PL:
    r=R[p]; m=r['m']; g=lambda k:np.array([x[k] for x in m if x.get(k) is not None],float)
    print(f"\n{p}: success {r['ok']}/{r['n']} = {100*r['ok']/max(1,r['n']):.1f}%")
    for k,lab in [('planning_time_s','plan s'),('path_ratio','joint ratio'),('exec_time_s','exec s'),('ee_max_dev_m','TCP dev m'),('joint_waste_rad','waste rad'),('min_clearance_mm','wall mm'),('min_contents_clearance_mm','truss mm'),('tries','tries')]:
        v=g(k)
        if len(v): print(f"  {lab:12s} med {np.median(v):.3f}  p95 {q(v,95):.3f}  p5 {q(v,5):.3f}  max {v.max():.3f}")
    if r['spread']: print(f"  spread mm   med {1000*np.median(r['spread']):.0f}  p95 {1000*q(r['spread'],95):.0f}")
    t=g('tries')
    if len(t): print(f"  tries=1: {np.mean(t==1)*100:.0f}%  tries>=20: {np.mean(t>=20)*100:.1f}%  ratio>thr after retry: {np.mean(g('path_ratio')>(1.3 if '1.3' in p else 1.5))*100:.1f}%")

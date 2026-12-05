"""Audit identical exogenous programs, the first divergent action, and actual subsequent motion."""
import hashlib
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from design import D,dump

def rd(p):return json.loads(p.read_text())

def run(stage):
    folder=D/stage;s=rd(folder/'design.json');rows=[];packets=0;slots=[]
    delays={k:(.01265+v['isp_detector_ms'][1]*.001) for k,v in rd(D/'phases.json').items()}
    times=np.arange(84)/50.;centers=(np.arange(50)+.5)/30.
    for i,center in enumerate(centers):
        a=[]
        for k,lag in [('mhc',delays['mhc']),('wiener',delays['wiener']),('tiny',delays['reg5edge']),('tiny-earlier-1us',delays['reg5edge']-.000001)]:
            use=np.flatnonzero(times>=center+lag-1e-10)
            a.append(int(use[0]) if len(use) else -1)
        slots.append(dict(frame=i,mhc=a[0],wiener=a[1],tiny=a[2],tiny_earlier_1us=a[3]))
    assert all(v['mhc']==v['wiener']==v['tiny_earlier_1us'] for v in slots)
    for c in s['clips']:
        arms=list(s['arms'])
        if (folder/'runs'/c['clip_id']/'tiny-matched/vision/audit.json').exists():arms.append('tiny-matched')
        modes={}
        for m in arms:
            path=folder/'runs'/c['clip_id']/m;a=rd(path/'vision/audit.json')
            with np.load(path/'vision/observations.npz') as z:t,p,q=[z[k] for k in ('clocks','position','orientation')]
            hashraw=rd(path/'vision/input-hashes.json');w=a['writes'];packets+=len(w)
            assert all(x['hash'] and x['ipc_ms']>=0 for x in w)
            modes[m]=(t,p,q,w,hashraw,a['images'])
        t0,p0,q0,w0,h0,ims=modes['mhc']
        for m,(t,p,q,w,h,images) in modes.items():
            n=min(len(t),len(t0));wn=min(len(w0),len(w))
            for i in range(wn):assert w0[i]['t']==w[i]['t'] and abs(w0[i]['vy']-w[i]['vy'])<1e-7
            bad=[i for i in range(wn) if w0[i]['hash']!=w[i]['hash']]
            yaw=[i for i in range(wn) if abs(w0[i]['u']-w[i]['u'])>1e-7]
            tick0=w[bad[0]]['t'] if bad else t[n-1]
            pre=t[:n]<=tick0+1e-10
            pd=np.linalg.norm(p[:n]-p0[:n],axis=1)
            rot=Rotation.from_quat(q[:n,[1,2,3,0]]);old=Rotation.from_quat(q0[:n,[1,2,3,0]])
            deg=(rot.inv()*old).magnitude()*180/np.pi
            ids=[j for j in range(min(len(h),len(h0))) if images[j]['center']+.010<=tick0+1e-9]
            rows.append(dict(case=c['clip_id'],arm=m,first_joint_difference_s=None if not bad else float(tick0),
                first_yaw_difference_s=None if not yaw else float(w[yaw[0]]['t']),
                before_first_joint_max_mm=float(1000*pd[pre].max()),before_first_joint_max_deg=float(deg[pre].max()),
                common_raw_frames=len(ids),identical_raw_frames=sum(h[i]==h0[i] for i in ids),
                repacked_first_frame_equal=bool(h0 and h and h0[0]==h[0]),
                total_joint_differences=len(bad),total_following_max_mm=float(pd.max()*1000),total_following_max_deg=float(deg.max())))
    summary=dict(physical_writes=packets,worlds=len(s['clips']),comparisons=len(rows),same_input_raw=sum(r['identical_raw_frames'] for r in rows),
        total_prefix_raw=sum(r['common_raw_frames'] for r in rows),same_first_frame=sum(r['repacked_first_frame_equal'] for r in rows),
        equal_phase_sensitivity=sum(v['mhc']==v['tiny_earlier_1us'] for v in slots),total_phase_assignments=len(slots),
        one_extra_slot=sum(v['mhc']>=0 and v['tiny']>=0 and v['tiny']==v['mhc']+1 for v in slots))
    dump(folder/'causal-audit.json',dict(summary=summary,rows=rows,slots=slots,delays=delays))
if __name__=='__main__':run(sys.argv[1])

import h5py
import numpy as np
from source import CACHE,H,load,read,write
import sys
sys.path.insert(0,str(H))
from aggregate import ARMS
ride='calibration'
d,_,_=load(ride);left=d['left_t'];rows=read(ride+'-timing.json')
with h5py.File(CACHE/'short/data.h5') as h:
    t=h['robot/low_cmd/t'][:];q=h['robot/low_cmd/motor_q'][:,:12]
assert t.ndim==1 and len(t)==len(q) and q.shape[1]==12 and np.all(np.diff(t)>=0)
res={};slack=[];raw=[]
with np.load(H/(ride+'-points.npz')) as pts:
    for rec in rows:
        frame=rec['ids'][-1];i=t.searchsorted(left[frame],'left')
        avail=i<len(t) and t[i]<left[frame+1] and t[i]-left[frame]<=.010 and np.isfinite(q[i]).all()
        budget=(t[i]-left[frame])*1000 if avail else None
        if avail:slack.append(float(budget))
        raw.append(dict(frame=frame,available=bool(avail),slack=budget,cmd_index=int(i) if avail else None))
        key=rec['key'];ref=pts[key+'_ref'];ko=np.isfinite(ref).all(1);base=pts[key+'_base_ok']
        for a in ARMS:
            totals=res.setdefault(a,dict(eligible_frame_points=0,verified_points=0,failed_verified=0,correct_on_time=0,rescued_on_time=0))
            if not avail:continue
            timing=rec['time'][a];xy=pts[key+'_'+a]
            accurate=np.isfinite(xy).all(1)&ko&(np.linalg.norm(xy-ref,axis=1)<=2)
            on_time=accurate&(np.where(base,timing['first'],timing['total'])<=budget)
            for k,v in [('eligible_frame_points',len(ko)),('verified_points',ko.sum()),('failed_verified',sum(ko&~base)),('correct_on_time',sum(on_time)),('rescued_on_time',sum(on_time&~base))]:totals[k]+=int(v)
write('motor-clock.json',dict(source='robot/low_cmd/t, robot/low_cmd/motor_q[:,:12]',short_only=True,
    n_low_cmd=len(t),command_interval_ms=np.percentile(np.diff(t)*1000,[10,50,90]).tolist(),assigned=len(raw),opportunities=len(slack),
    slack_p10_p50_p90_ms=np.percentile(slack,[10,50,90]).tolist() if slack else None,policies=res,by_frame=raw))

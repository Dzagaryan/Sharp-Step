"""Register physical pictures exclusively by timestamps and the previous schedules."""
from pathlib import Path
import hashlib,json
import numpy as np
import cv2
import h5py

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PROJECT=BASE.parents[1]
CACHE=PROJECT/'cache/octosense'
OLD=BASE.parent/'sharpstep-campaign-20261128'
SIM=BASE/'stereo-correspondence'
RIDES={'short':'calibration','long':'holdout'}
def read(p):return json.loads(p.read_text())
def write(p,v):
    p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n');tmp.replace(p)
def nearest(time,x):
    i=np.searchsorted(time,x).clip(1,len(time)-1)
    return np.where(abs(time[i]-x)<abs(time[i-1]-x),i,i-1)
def data(ride):
    with np.load(CACHE/(RIDES[ride]+'-channels')/'channels.npz') as z:return dict(z)
def rig(z):
    original=(480,364);scale=np.diag([*np.divide(original,z['resolution']),1.]);k=[scale@z[s+'_intrinsics'] for s in ('left','right')]
    distort=[z[s+'_dist'] for s in ['left','right']]
    T=np.linalg.inv(z['right_to_left']);r1,r2,p1,p2,*_=cv2.stereoRectify(k[0],distort[0],k[1],distort[1],original,T[:3,:3],T[:3,3],alpha=0)
    maps=[cv2.initUndistortRectifyMap(ki,di,rr,pp,original,cv2.CV_16SC2) for ki,di,rr,pp in zip(k,distort,[r1,r2],[p1,p2])]
    crop=np.array([[1.,0.,-48.],[0.,1.,-74.],[0.,0.,1.]])
    p=[crop@pp for pp in (p1,p2)]
    assert -p[1][0,3]>0 and p[0][0,3]==0
    return dict(K=[v[:,:3] for v in p],P=p,sign=1,size=(384,216),maps=maps,r1=r1,baseline=-p[1][0,3]/p[1][0,0])
def ranges(ride,z,strict=True):
    category=RIDES[ride];left,right=z['left_t'],z['right_t']
    target=read(BASE/'physical-target-at-time/design.json')[category]['windows']
    old=read(OLD/'physical-pose-rescue/design.json')[category]['windows']
    temporal=read(BASE/'physical-temporal-rescue/design.json')[category]
    frame_intervals=[]
    for v in target:frame_intervals.append((v['left'][0],v['left'][-1]))
    for v in old:frame_intervals.append((v['left_ids'][0],v['left_ids'][-1]))
    starts=np.arange(1,92,18) if ride=='short' else [31,159,286,414,541,669]
    for b,sec in enumerate(starts):
        file=OLD/'physical-pose/frames'/f'{category}-left-{b}.npz'
        with np.load(file) as z0:
            for ii in z0['frame_id'].reshape(6,12):frame_intervals.append((ii[0]-11,ii[-1]))
        a,b=nearest(left,left[0]+sec+np.array([450,486])/30)
        frame_intervals.append((a-11,b))
    for v in temporal:frame_intervals.append((v['ids'][0]-11,v['ids'][-1]))
    if ride=='long':
        for v in read(BASE/'physical-streaming-pose/design.json')['new']:frame_intervals.append((v['j']-11,v['ids'][-1]))
    broad=[tuple(nearest(left,left[0]+sec+np.array([-.02,16.02]))) for sec in starts]
    all_periods=frame_intervals+(broad if strict else [])
    out=np.zeros(len(left),bool)
    for a,b in all_periods:out[max(0,a-2):min(len(out),b+3)]=True
    return out,dict(previous_pose_or_warmup_intervals=len(frame_intervals),previous_16s_acquisition_blocks=len(broad),excluded_source_frames=int(out.sum()))
def design(ride,slots,strict=True):
    z=data(ride);t=z['left_t'];rt=z['right_t'];excluded,audit=ranges(ride,z,strict)
    cumulative=np.r_[0,np.cumsum(excluded)];eligible=[]
    for j in np.arange(100,len(t)-150):
        if cumulative[j+38]!=cumulative[j]:continue
        ii=nearest(t,t[j]+np.arange(12)/30)
        if ii[-1]-ii[0]>38 or excluded[ii[0]:ii[-1]+1].any():continue
        ri=nearest(rt,t[ii[[0,5]]])
        if max(abs(rt[ri]-t[ii[[0,5]]]))>.002:continue
        if np.max(abs(t[ii]-(t[j]+np.arange(12)/30)))>.0055:continue
        eligible.append((int(j),ii,ri))
    chosen=[];used=excluded.copy();edges=np.linspace(0,len(t),9)
    for b in range(8):
        boundaries=np.linspace(edges[b],edges[b+1],slots+1)
        for s in range(slots):
            lo,hi=boundaries[s:s+2];middle=(lo+hi)/2
            options=[v for v in eligible if lo<=v[0]<hi and v[1][-1]<edges[b+1]]
            for j,ii,rr in sorted(options,key=lambda v:(abs(v[0]-middle),v[0])):
                if used[max(0,j-1):ii[-1]+2].any():continue
                used[max(0,j-1):ii[-1]+2]=True
                chosen.append(dict(block=b,slot=s,j=j,left=ii.tolist(),right=rr.tolist(),duration_s=float(t[ii[-1]]-t[j]),
                   sync_ms=(1000*(rt[rr]-t[ii[[0,5]]])).tolist()))
                break
    for w in chosen:
        assert not excluded[w['left'][0]:w['left'][-1]+1].any()
    audit.update(available_starts=len(eligible),blocks=np.bincount([w['block'] for w in chosen],minlength=8).tolist())
    return dict(ride=ride,windows=chosen,audit=audit)
if __name__=='__main__':
    for label,ride,slots,strict in [('short-strict','short',8,True),('short','short',8,False),('long','long',12,True)]:
        info=design(ride,slots,strict);write(HERE/(label+'-schedule.json'),info);print(label,info['audit'])

"""Evaluator side only; the causal worker never reads sharp targets, depth, camera poses or truth."""
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
SRC=D.parent/'confirm'
def landmark(point,depth,pos,rot):
    if point is None:return np.zeros((12,2)),np.zeros(12,bool)
    px=np.asarray(point);a,b=np.rint(px).astype(int);z=depth[0,b,a]
    local=np.r_[1.,(np.array([191.5,107.5])-px)/276]*z
    world=pos[0]+rot[0]@local;r=np.einsum('ti,tij->tj',world-pos,rot)
    xy=np.array([191.5,107.5])-276.*r[:,1:]/np.maximum(.001,r[:,:1])
    ij=np.rint(xy).astype(int);c=np.array([depth[i,np.clip(v,0,215),np.clip(u,0,383)] for i,(u,v) in enumerate(ij)])
    visible=(r[:,0]>.1)&(xy>=[2,2]).all(1)&(xy<=[381,213]).all(1)&(abs(c-r[:,0])<=.035+.03*r[:,0])
    np.testing.assert_allclose(xy[0],px,atol=.0002);return xy,visible
def psnr(a,b):
    e=np.mean(((a.astype('f4')-b)/255.)**2)
    return float(-10*np.log10(max(e,1e-14)))
def score(rec,buffer):
    key,start,l,ms,adc,mode=rec['job']
    with np.load(SRC/'labels'/key/f'{start}.npz') as ar:
        gt=ar['sharp'];xy,vis=landmark(rec['point'],ar['depth'],ar['pos'],ar['rot'])
    logs={(v['i'],v['slot']):v for v in rec['logs']};motor=rec['motor'];rows=[]
    black=np.zeros_like(gt[0]);slot=int(mode in ('dual','full'))
    def err(i,k):
        if k not in logs or not vis[i] or not logs[k]['ok']:return 2.,False
        dist=float(np.linalg.norm(xy[i]-logs[k]['xy'])/2)
        return min(2.,dist),dist<=.75
    for i,stamp in enumerate(rec['stamps']):
        t=stamp['center'];due=t+1e9/30
        hits=[r for r in motor if r['fid']==i];available=[r for r in motor if r['recv']<=due and r['fid']>=0]
        at=hits[0]['recv'] if hits else None;last=available[-1] if available else None
        k=(last['fid'],last['slot']) if last else (-1,-1)
        old=buffer[k[1],k[0]] if last else black
        own_e,own_ret=err(i,(i,slot));err_ready,ret_ready=err(i,k)
        best=[r for r in motor if r['nominal']>=t+(ms/2+adc)*1e6-1]
        bound=(best[0]['nominal']-t)*1e-6 if best else None
        rows.append(dict(i=i,visible=bool(vis[i]),truth=xy[i].tolist(),fresh=bool(at is not None and at<=due),
            age=(at-t)*1e-6 if at is not None else None,ideal_age=bound,own_db=psnr(buffer[slot,i],gt[i]),own_epe=own_e,
            own_ret=bool(own_ret),buf_db=psnr(old,gt[i]),buf_epe=err_ready,buf_ret=bool(ret_ready),buf_fid=k[0],buf_slot=k[1],
            output_epoch=t,first_motor=at,readout=(stamp['entered']-stamp['due'])*1e-6))
    return rows

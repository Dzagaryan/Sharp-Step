"""Replication of original ordinary bearing fixation: identical optics/terrain, same central-point criterion as the original motor authority study."""
import numpy as np
from evaluate import D,MODE,est,read,write,qa
from controller import visual_pair,frame_indices,MID,view
from observations import rays,mirror_at
from authority import score_pt
def branch(s):
    b=s['packet']['apply_sim_s'];cut=b-.020;j,old,now=frame_indices(cut)
    p=D/'runs'/s['clip_id']
    with np.load(p/'zero'/'optical-prefix.npz') as z:
        xy,past,valid=visual_pair(z['frame'+str(j-1)],z['frame'+str(j)])
    good=np.flatnonzero(valid) if np.any(valid) else np.arange(len(valid))
    i=int(good[np.argmin(((xy[good]-MID)**2).sum(1))]);uv=xy[i:i+1]
    result=[]
    for mode in MODE:
        with np.load(p/mode/'physics/trajectory.npz') as z:q=qa(z)
        if mode=='zero':
            cam=view(s,q,b);pc,rc=q(np.array([now]));cam.paint(pc[0],rc[0]);point=(rays(uv)*mirror_at(cam.depth,uv)[:,None])@rc[0].T+pc[0]
        proj,seen=score_pt(point,cam,q,b+.035);err=min(48.,abs(proj[0,0]-uv[0,0])/2) if seen[0] else 48.
        result.append(float(err))
    return dict(clip=s['clip_id'],uv=uv[0].tolist(),feature=i,observed=bool(valid[i]),loss=result)
def main():
    design=read(D/'design.json');r={}
    for s in design['clips']:r.setdefault(s['family'],[]).append(branch(s))
    vals=np.array([[y['loss'] for y in ff] for ff in r.values()])
    assert vals.shape==(30,3,3)
    for cases in r.values():assert all(q['uv']==cases[0]['uv'] for q in cases)
    neutral=vals[:,:,0].mean(1);blind=vals.mean(1).min(1);aware=vals.min(2).mean(1)
    opt=vals.argmin(2)
    write(D/'original-results.json',dict(n=30,neutral=est(neutral),blind_oracle=est(blind),informed_oracle=est(aware),
        branch_specific_gain=est(blind-aware),overall_authority=est(neutral-aware),
        all_three_same_optimum=int(np.sum((opt==opt[:,:1]).all(1))),raw=r))
if __name__=='__main__':main()

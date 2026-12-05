"""Generate optical pairs, causal observations and geometry-only labels on both siblings."""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from envrun import ROOT, OLD
import clearance
import data
from data import read,dump
from pipeline import Recording

def load_geometry(r):
    return clearance.imaging.geometry(ROOT,{"clip_id":r["cid"],"scene_seed":r["scene"]})

def build_family(rows):
    changed=set()
    scenes=[]
    floor_shift=0.
    for r in rows:
        geom=load_geometry(r)
        view=geom[-1]
        ticks=clearance.local_ticks(r,view)
        if r["split"]=="reversal" and ticks[:,2].min()<view.bounds[2]:
            floor_shift=max(floor_shift,float(view.bounds[2]-ticks[:,2].min()+.10))
        assert not np.any(ticks[:,:2]<view.bounds[:2]) and not np.any(ticks>view.bounds[3:])
        boxes=view.boxes
        hit=((ticks[:,None]>=boxes[None,:,:3])&(ticks[:,None]<=boxes[None,:,3:])).all(2).any(0)
        changed.update(np.flatnonzero(hit))
        scenes.append(geom)
    for r,geom in zip(rows,scenes):
        dest=ROOT/"dataset"/r["key"]
        if (dest/"complete.json").exists():continue
        dest.mkdir(exist_ok=True,parents=True)
        pose,centers,p,rot,view=geom
        view.bounds[2]-=floor_shift
        assert np.all(clearance.local_ticks(r,view)[:,2]>=view.bounds[2])
        for idx in changed:
            box=view.boxes[idx]
            box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        ticks=clearance.local_ticks(r,view)
        assert not ((ticks[:,None]>=view.boxes[None,:,:3])&(ticks[:,None]<=view.boxes[None,:,3:])).all(2).any()
        view.call=clearance.imaging.fast_sharp()
        shape=(len(r["ids"]),216,384,3)
        raw=np.lib.format.open_memmap(dest/"raw.npy","w+",dtype="u1",shape=shape)
        sharp=np.lib.format.open_memmap(dest/"sharp.npy","w+",dtype="u1",shape=shape)
        for j,i in enumerate(r["ids"]):
            view.paint(p[i],rot[i])
            sharp[j]=clearance.imaging.render.to_uint8(view.linear)
            ts,_=clearance.imaging.render.quadrature(centers[i:i+1],20,48)
            raw[j]=data.noisy(clearance.imaging.kernel(view,*pose(ts[0])),r["scene"],i)
        raw.flush();sharp.flush()
        motion=Path(r["motion"])
        rec=Recording(motion,motion.parents[1]/"wire.json",True)
        s=[];c=[];gyro=[];changed_yaw=[]
        avail=rec.z["body_command_available_s"]
        yaw=rec.z["body_command_m_s_rad_s"][:,2]
        for i in r["ids"]:
            center=(i+.5)/30
            obs=rec.frame(center,True,True)
            s.append(obs["s"][0]);c.append(obs["c"][0]);gyro.append(obs["gyro"][0])
            close=center+.010
            changed_yaw.append(np.any((avail[1:]<=close)&(avail[1:]>close-.1)&(np.abs(np.diff(yaw))>=.1)))
        truth=data.fast.truth(data.source(r),np.array(centers)[r["ids"]]).astype("f4")
        np.savez(dest/"features.npz",truth=truth,s=s,c=c,gyro=gyro,changed_yaw=changed_yaw,ids=r["ids"])
        dump(dest/"complete.json",dict(frames=len(raw),floor_lowered_m=floor_shift,moved_props=sorted(map(int,changed))))
        print(r["key"],len(raw),flush=True)

if __name__=="__main__":
    rows=read(ROOT/"routes.json")
    with ProcessPoolExecutor(4) as pool:list(pool.map(build_family,[rows[i:i+2] for i in range(0,len(rows),2)]))

"""Generate and score a supplemental physical test with in-exposure camera returns."""
from collections import defaultdict
import os
from pathlib import Path
import sys
import traceback
import numpy as np
from study_data import HERE, PREVIOUS, save_json, write_rows
from data import read,source,noisy
from return_pilot import OFFSETS,count_by_phase,select
from coldstart import padded
import acquisition as ac
import clearance
import reversal

ROOT=HERE/"rare-returns"
def design():
    rng=np.random.default_rng(128906)
    template=read(HERE/"maneuvers/design.json")
    examples=defaultdict(list)
    for clip in template["clips"]:
        if clip["split"]=="development":examples[clip["family"]].append(clip)
    earlier=[HERE/"maneuvers",HERE/"prospective-1",HERE/"prospective-2",PREVIOUS,PREVIOUS/"reversal",PREVIOUS.parent/"go2-deblur-multimodal-20261204"]
    used={r["seed"] for root in earlier for r in read(root/"routes.json")}
    clips=[];rows=[]
    for i,world in enumerate(rng.choice(np.arange(741000000,741999999),64,replace=False)):
        family=f"return-{i:03}"
        parent=rng.choice(sorted(examples))
        pose=dict(zip(("x","y","yaw"),map(float,rng.uniform([-.25,-.25,-.25],[.25,.25,.25]))))
        assert world not in used
        for template_clip in examples[parent]:
            c=dict(template_clip);tag=c["branch"];key=family+"-"+tag
            c.update(clip_id=key,seed=int(world),scene_seed=int(world)+1000000,family=family,split="return",initial_pose=pose)
            clips.append(c)
            rows.append(dict(key=key,cid=key,family=family,kind=tag,split="return",source="render",seed=int(world),scene=c["scene_seed"],
                             development_profile=parent,motion=str(ROOT/"physical"/key/"physics/trajectory.npz")))
    spec=dict(template,master_seed=128906,clips=clips)
    p=ROOT/"design.json"
    if p.exists() and read(p)!=spec:raise ValueError("Existing route design differs")
    save_json(p,spec);save_json(ROOT/"routes.json",rows)
    return clips,rows

def build(rows):
    family=rows[0]["family"]
    mark=ROOT/"coverage"/(family+".json")
    if mark.exists():return
    phases=[count_by_phase(source(r)) for r in rows]
    idx=select(phases)
    geoms=[clearance.imaging.geometry(ROOT,dict(clip_id=r["key"],scene_seed=r["scene"])) for r in rows]
    shifts=set();floor=0.
    for r,geom in zip(rows,geoms):
        v=geom[-1];ticks=clearance.local_ticks(r,v)
        if ticks[:,2].min()<v.bounds[2]:floor=max(floor,float(v.bounds[2]-ticks[:,2].min()+.10))
        if (ticks[:,:2]<v.bounds[:2]).any() or (ticks>v.bounds[3:]).any():raise ValueError(r["key"])
        hit=((ticks[:,None]>=v.boxes[None,:,:3])&(ticks[:,None]<=v.boxes[None,:,3:])).all(2).any(0)
        shifts.update(np.flatnonzero(hit))
    coverage=[];labels=[]
    for r,phase,geom in zip(rows,phases,geoms):
        ts,eligible,strength,frac=phase[idx];jj=np.flatnonzero(eligible)
        coverage.append(dict(route=r["key"],frames_total=len(ts),returned=len(jj),default_phase_count=int(phase[0][1].sum())))
        if not len(jj):continue
        pose,_,_,_,v=geom
        v.bounds[2]-=floor
        for k in shifts:
            box=v.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        ticks=clearance.local_ticks(r,v)
        if ((ticks[:,None]>=v.boxes[None,:,:3])&(ticks[:,None]<=v.boxes[None,:,3:])).all(2).any():raise ValueError(r["key"])
        v.call=clearance.imaging.fast_sharp()
        rec=padded(r)
        for j in jj:
            t=ts[j]
            pos,rot=pose(np.array([t]));v.paint(pos[0],rot[0]);y=clearance.imaging.render.to_uint8(v.linear)
            samples,_=clearance.imaging.render.quadrature(np.array([t]),20,48)
            x=noisy(clearance.imaging.kernel(v,*pose(samples[0])),r["scene"],int(j))
            obs=rec.frame(t,True,True)
            path=ROOT/"frames"/(r["key"]+"-"+str(j)+".npz");path.parent.mkdir(exist_ok=True)
            tmp=path.with_suffix(".partial.npz")
            np.savez(tmp,x=x,y=y,**{k:obs[k] for k in ("s","c","gyro")});tmp.replace(path)
            labels.append(dict(family=family,route=r["key"],frame=int(j),center_s=t,length_px=strength[j],chord_fraction=frac[j],
                               file=str(path.relative_to(ROOT))))
    save_json(mark,dict(family=family,phase_index=idx,phase_s=OFFSETS[idx],coverage=coverage,frames=labels))
def generate():
    clips,rows=design()
    ac.HERE=ROOT;ac.__file__=str(Path(__file__).resolve())
    for i in range(0,len(clips),2):
        ac.lane((6,clips[i:i+2]));build(rows[i:i+2])
    cov=[read(p) for p in sorted((ROOT/"coverage").glob("*.json"))]
    assert len(cov)==64
    frames=[f for r in cov for f in r["frames"]]
    if frames:write_rows(ROOT/"frames.csv",frames)
    save_json(ROOT/"population.json",dict(families_total=len(cov),families_with_events=sum(bool(r["frames"]) for r in cov),
              frames=len(frames),routes=len({r["route"] for r in frames}),candidate_frames=len(cov)*2*149))
if __name__=="__main__":
    if sys.argv[1]=="one":
        reversal.DEST=ROOT
        try:reversal.continuous_capture(sys.argv[2],Path(sys.argv[3]))
        except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    (generate if sys.argv[1]=="generate" else design)()

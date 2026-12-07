"""Generate static close visual walls without changing the paired cameras or their telemetry."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from copy import copy
import multiprocessing
import numpy as np
from crossed_exposures import setup,reference
from data import noisy,read
from development_inputs import roles
from selection import digest
from study_data import HERE,save_json,write_rows
import clearance

ROOT=HERE/"near-walls"
u,v=np.meshgrid(np.linspace(0,383,9),np.linspace(0,215,7))
rays=np.column_stack((np.ones(u.size),-(u.ravel()-191.5)/276,-(v.ravel()-107.5)/276))

def clip_geometry(paths,margin):
    origin,basis=paths[0][3].origin,paths[0][3].basis
    local_paths=[]
    for xyz,central,rot,scene in paths:
        local_paths.append(((xyz-origin)@basis,(central-origin)@basis,rays@np.swapaxes(rot,1,2)@basis))
    points=np.concatenate([q[0] for q in local_paths])
    room=paths[0][3]
    bounds=room.bounds.copy()
    bounds[:3]=np.minimum(bounds[:3],points.min(0)-.02)
    bounds[3:]=np.maximum(bounds[3:],points.max(0)+.02)
    boxes=room.boxes.copy()
    for box in boxes:
        while ((points>=box[:3]-.001)&(points<=box[3:]+.001)).all(1).any():
            box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
    options=[]
    for axis in (0,1):
        for sign in (-1,1):
            bound=sign*(max(np.max(sign*p[:,axis]) for p,_,_ in local_paths)+margin)
            index=axis+3 if sign>0 else axis
            depths=[]
            for _,p,r in local_paths:
                d=np.full_like(r[:,:,axis],np.inf)
                np.divide(bound-p[:,None,axis],r[:,:,axis],out=d,where=sign*r[:,:,axis]>1.e-7)
                depths.extend(np.median(d,axis=1))
            options.append(dict(axis=axis,sign=sign,index=index,bound=float(bound),facing_close=int((np.array(depths)<.25).sum())))
    chosen=max(options,key=lambda k:k["facing_close"])
    for xyz,_,_ in local_paths:
        if np.min(chosen["sign"]*(chosen["bound"]-xyz[:,chosen["axis"]]))<margin-1.e-5:raise ValueError("Camera outside new room")
    return dict(**chosen,margin=margin,ranking=options,origin=origin.tolist(),basis=basis.tolist(),bounds=bounds.tolist(),boxes=boxes.tolist())

def register():
    by=defaultdict(list)
    for r in read(HERE/"maneuvers/routes.json"):
        if r["split"]=="development":by[r["family"]].append(r)
    specs=[]
    for split in ("train","development_validation"):
        for n,fam in enumerate(sorted(roles()[split])):
            paths=[];rs=by[fam]
            for r in rs:
                pose,t,p,rot,view=setup(r)
                with np.load(r["motion"]) as rec:
                    xyz=rec["camera_position_m"][0]
                paths.append((xyz,p,rot,view))
            plan=clip_geometry(paths,(.01,.025,.06,.12)[n%4])
            specs.extend(dict(split=split,route=r,plan=plan) for r in rs)
    lock=dict(protocol=digest(ROOT/"protocol.txt"),routes=specs)
    if (ROOT/"design.json").exists() and read(ROOT/"design.json")!=lock:raise ValueError("Registered close rooms changed")
    save_json(ROOT/"design.json",lock)
    return specs

def generate(spec):
    r,plan=spec["route"],spec["plan"]
    key=r["key"];output=ROOT/spec["split"]/key
    if (output/"ready.json").is_file():return
    output.mkdir(parents=True,exist_ok=True)
    pose,t,p,rot,v=setup(r)
    x,y=reference(r);original=v;v=copy(original);idx=plan["index"]
    for field in ("basis","origin","bounds","boxes"):setattr(v,field,np.array(plan[field]))
    v.bounds[idx]=plan["bound"]
    arrays={name:np.lib.format.open_memmap(output/(name+".partial.npy"),mode="w+",
           shape=(150,108,192) if name=="depth" else (150,216,384,3),dtype="f2" if name=="depth" else "u1") for name in ("raw","sharp","depth")}
    rows=[]
    for j in range(150):
        times,_=clearance.imaging.render.quadrature(t[j:j+1],20,48);pp,rr=pose(times[0])
        if j in (0,74,149):
            original.paint(p[j],rot[j])
            np.testing.assert_array_equal(clearance.imaging.render.to_uint8(original.linear),y[j])
            np.testing.assert_array_equal(noisy(clearance.imaging.kernel(original,pp,rr),r["scene"],j),x[j])
        relative=(pp-v.origin)@v.basis
        if np.min(plan["sign"]*(plan["bound"]-relative[:,plan["axis"]]))<=0:raise ValueError(key)
        v.paint(p[j],rot[j])
        depth=v.depth[::2,::2].astype("f2")
        if not (np.isfinite(depth)&(depth>0)).all():raise ValueError((key,j))
        arrays["sharp"][j]=clearance.imaging.render.to_uint8(v.linear)
        arrays["depth"][j]=depth
        arrays["raw"][j]=noisy(clearance.imaging.kernel(v,pp,rr),r["scene"],j)
        rows.append(dict(family=r["family"],route=key,frame=j,median_depth=float(np.median(depth)),pixels_near_fraction=float((depth<.25).mean())))
    for tag,a in arrays.items():
        a.flush();(output/(tag+".partial.npy")).replace(output/(tag+".npy"))
    write_rows(output/"depths.csv",rows)
    save_json(output/"ready.json",dict(frames=150,unchanged_native_witnesses=[0,74,149],wall=plan))
    print(key,plan["bound"],flush=True)

def summarize(specs):
    stats=[];all_frames=[]
    for split in ("train","development_validation"):
        with (HERE/"near-surface"/(split+"-frames.csv")).open() as f:
            old={(r["route"],r["frame"]):float(r["median_depth"]) for r in csv.DictReader(f)}
        keep=[]
        for spec in specs:
            if spec["split"]!=split:continue
            with (ROOT/split/spec["route"]["key"]/"depths.csv").open() as f:keep.extend([r for r in csv.DictReader(f) if (r["route"],r["frame"]) in old])
        if len(keep)!=len(old):raise ValueError(split)
        for r in keep:all_frames.append(dict(split=split,original_median_depth=old[r["route"],r["frame"]],**r))
        for maximum in (.05,.25,np.inf):
            k=[r for r in keep if float(r["median_depth"])<maximum]
            stats.append(dict(split=split,group=f"under_{maximum}" if np.isfinite(maximum) else "all",
                              frames=len(k),routes=len({r["route"] for r in k}),families=len({r["family"] for r in k})))
    write_rows(ROOT/"strong-frames.csv",all_frames);write_rows(ROOT/"coverage.csv",stats)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("step",choices=("design","generate","summarize"));s=p.parse_args().step
    specs=register() if s=="design" or not (ROOT/"design.json").exists() else read(ROOT/"design.json")["routes"]
    if s=="generate":
        with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context("spawn")) as workers:list(workers.map(generate,specs))
    if s!="design":summarize(specs)

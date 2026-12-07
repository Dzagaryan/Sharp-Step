"""Cross each new maneuver world with every terrain and both timely controller plan branches."""
import csv
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys
import traceback
import numpy as np
from study_data import HERE,PREVIOUS,ARMS,write_rows,save_json
from confirmation_data import build_fresh,coldstart
from next_cohort import labels
from data import read
from selection import digest
from terrain_surface import capture as capture_surface
import acquisition as ac
import reversal

ROOT=HERE/"matched-terrain"
TERRAINS=("flat","wave","uneven")
def roster():
    template=read(HERE/"maneuvers/design.json")
    examples=defaultdict(list)
    for r in template["clips"]:
        if r["split"]=="development":examples[r["family"]].append(r)
    old=[PREVIOUS,PREVIOUS/"reversal",PREVIOUS.parent/"go2-deblur-multimodal-20261204",*[HERE/v for v in ("prospective-1","prospective-2","prospective-3","rare-returns","innovation-maneuvers","maneuvers")]]
    used={int(r[k]) for d in old for r in read(d/"routes.json") for k in ("seed","scene")}
    rng=np.random.default_rng(1262608)
    seeds=rng.choice(np.arange(762000000,762999999),size=6,replace=False)
    templates=rng.choice(sorted(examples),size=6,replace=False)
    clips=[];rows=[]
    for i,(seed,model) in enumerate(zip(seeds,templates)):
        family=f"cross-terrain-{i:02}";seed=int(seed);scene=seed+1000000
        if {seed,scene}&used:raise ValueError("Repeated seed")
        pose=dict(zip(("x","y","yaw"),map(float,rng.uniform([-.25,-.25,-.25],[.25,.25,.25]))))
        for terrain in TERRAINS:
            for prev in examples[model]:
                branch=prev["branch"];key=family+"-"+terrain+"-"+branch
                c=dict(prev,clip_id=key,seed=seed,scene_seed=scene,family=family,split="prospective",surface=terrain,initial_pose=pose)
                clips.append(c);rows.append(dict(key=key,cid=key,family=family,seed=seed,scene=scene,kind=branch,terrain=terrain,split="prospective",
                               source="render",ids=list(range(8,150)),motion=str(ROOT/"physical"/key/"physics/trajectory.npz")))
    if len(clips)!=36:raise ValueError(len(clips))
    for f in {r["family"] for r in clips}:
        for branch in ("hold","alternate"):
            subset=[r for r in clips if (r["family"],r["branch"])==(f,branch)]
            if {r["surface"] for r in subset}!=set(TERRAINS):raise ValueError(f)
            for tag in ("initial_pose","command_waypoints","packet","seed","scene_seed"):
                if not all(r[tag]==subset[0][tag] for r in subset):raise ValueError((f,tag))
    for p,val in ((ROOT/"design.json",dict(template,master_seed=1262608,clips=clips)),(ROOT/"routes.json",rows)):
        if p.exists() and read(p)!=val:raise ValueError(p)
        save_json(p,val)
    return clips,rows

def acquire():
    clips,rows=roster();ac.HERE=ROOT;ac.__file__=str(Path(__file__).resolve());ac.lane((7,clips))
    build_fresh.ROOT=ROOT
    by=defaultdict(list)
    for r in rows:by[r["family"]].append(dict(r,split="reversal"))
    with ProcessPoolExecutor(3) as pool:list(pool.map(build_fresh.build_family,by.values()))
    coldstart.source_for=lambda split:ROOT;coldstart.build("prospective");labels(ROOT)
    count=0;motions=set();surfaces={}
    for r in rows:
        meta=read(Path(r["motion"]).with_name("metadata.json"))
        if meta["terrain_id"]!=r["terrain"]:raise ValueError(r["key"])
        surface=Path(r["motion"]).with_name("terrain-surface.npz")
        with np.load(surface) as mesh:
            points=mesh["vertices_world_m"];faces=mesh["triangles"]
            if not np.isfinite(points).all() or faces.min()<0 or faces.max()>=len(points):raise ValueError(surface)
            import hashlib
            identity=hashlib.sha256(points.tobytes()+faces.tobytes()).hexdigest()
        match=(r["family"],r["terrain"])
        if surfaces.setdefault(match,identity)!=identity:raise ValueError(("Paired branches have different physical terrain",match))
        motions.add(digest(Path(r["motion"])))
        d=ROOT/"dataset"/r["key"]
        with np.load(d/"features.npz") as f:
            if f["s"].shape!=(142,10,50) or f["c"].shape!=(142,10,21) or not np.isfinite(f["truth"]).all():raise ValueError(r["key"])
        for n in ("sharp","raw"):
            if np.load(d/(n+".npy"),mmap_mode="r").shape!=(142,216,384,3):raise ValueError(r["key"])
        with np.load(ROOT/"coldstart"/(r["key"]+".npz")) as f:
            if f["x"].shape!=f["y"].shape or f["x"].shape!=(8,216,384,3):raise ValueError(r["key"])
        count+=150
    if len(motions)!=36 or count!=5400:raise ValueError("Incomplete new routes")
    save_json(ROOT/"cohort-check.json",dict(routes=36,frames=count,independent_families=6,terrains=list(TERRAINS),verified_motion_files=len(motions),matched_surface_pairs=len(surfaces)))

if __name__=="__main__":
    if sys.argv[1]=="one":
        dest=Path(sys.argv[3]);reversal.DEST=dest.parents[1]
        try:capture_surface(sys.argv[2],dest,reversal.continuous_capture)
        except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    if sys.argv[1]=="design":roster()
    elif sys.argv[1]=="acquire":acquire()
    else:raise ValueError(sys.argv[1])

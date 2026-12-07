"""Measure optical occlusion during exposure before comparing restored RGB on held-out families."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
import numpy as np
from crossed_exposures import setup
from development_inputs import roles
from selection import digest
from study_data import HERE, ARMS, save_json, write_rows
from data import read
from convergence_validation import compare, load_frames, PAIRS
from collections import defaultdict

ROOT=HERE/"shutter-visibility"
V,U=np.mgrid[2:216:4,2:384:4]
RAYS=np.stack((np.ones_like(U),-(U-191.5)/276.,-(V-107.5)/276.),axis=-1)
NODES=np.linspace(-.010,.010,5)
FIELDS=("occluded","outside")


def rows(path):
    with path.open() as stream:return list(csv.DictReader(stream))


def classify(points, position, rotation, depth):
    local=(points-position)@rotation
    z=local[...,0]
    safe=np.where(z>1.e-8,z,1)
    u=191.5-276.*local[...,1]/safe
    v=107.5-276.*local[...,2]/safe
    inside=(z>1.e-8)&(u>=0)&(u<383)&(v>=0)&(v<215)
    i=np.floor(u).clip(0,382).astype(int);j=np.floor(v).clip(0,214).astype(int)
    four=np.stack((depth[j,i],depth[j,i+1],depth[j+1,i],depth[j+1,i+1]))
    occluded=inside&(np.isfinite(four)&(four>0)&(four<z-.01-.02*z)).all(0)
    return occluded,~inside


def check():
    origin=np.zeros(3);eye=np.eye(3);z=np.ones((216,384))*3
    points=RAYS*3
    hidden,outside=classify(points,origin,eye,z)
    assert not hidden.any() and not outside.any()
    z[40:100,100:160]=1
    hidden,outside=classify(points,origin,eye,z)
    np.testing.assert_array_equal(hidden,(U>=100)&(U+1<160)&(V>=40)&(V+1<100))
    assert not outside.any()
    h,o=classify(points, np.array([4.,0,0]), eye, z)
    assert o.all() and not h.any()
    # Coarse depth holes cannot declare a false occluder.
    z[40:100:2,100:160:2]=np.nan
    h,_=classify(points,origin,eye,z)
    assert not h.any()


def trace_view(scene, points, valid, positions, rotations):
    hidden=np.zeros(valid.shape,dtype=bool);outside=np.zeros_like(hidden)
    sum_hidden=0;sum_outside=0
    for p,r in zip(positions,rotations,strict=True):
        scene.paint(p,r)
        h,o=classify(points,p,r,scene.depth)
        h&=valid;o&=valid
        hidden|=h;outside|=o
        sum_hidden+=h.sum();sum_outside+=o.sum()
    count=int(valid.sum())
    if not count:raise ValueError("No visible central scene points")
    return dict(occluded=hidden.sum()/count,outside=outside.sum()/count,both=(hidden&outside).sum()/count,
                mean_occluded=sum_hidden/(len(positions)*count),mean_outside=sum_outside/(len(positions)*count))


def render_route(spec):
    r,ids=spec
    dest=ROOT/"routes"/(r["key"]+".csv")
    if dest.exists():return
    pose,centers,p,rot,scene=setup(r)
    reference=np.load(HERE/"geometry-labels"/(r["key"]+".npy"),mmap_mode="r")
    out=[]
    for j in sorted(ids):
        scene.paint(p[j],rot[j])
        depth=scene.depth[V,U].copy()
        np.testing.assert_array_equal(depth.astype("f2"),reference[j,1::2,1::2])
        valid=np.isfinite(depth)&(depth>0)
        points=(RAYS*np.where(valid,depth,1.)[...,None])@rot[j].T+p[j]
        identity,off=classify(points,p[j],rot[j],scene.depth)
        if (identity&valid).any() or (off&valid).any():raise ValueError(("Centre reprojection",r["key"],j))
        five=trace_view(scene,points,valid,*pose(centers[j]+NODES))
        record=dict(family=r["family"],route=r["key"],frame=j,valid_pixels=int(valid.sum()),**five,
                    occluded48="",outside48="",both48="",mean_occluded48="",mean_outside48="")
        if j%10==0:
            from crossed_exposures import clearance
            times,_=clearance.imaging.render.quadrature(centers[j:j+1],20,48)
            fine=trace_view(scene,points,valid,*pose(times[0]))
            record.update({k+"48":v for k,v in fine.items()})
        out.append(record)
    write_rows(dest,out)
    print(r["key"],len(ids),flush=True)


def collect(split):
    rr={r["key"]:r for r in read(HERE/"maneuvers/routes.json") if r["family"] in roles()[split]}
    data=rows(HERE/"ground-plane"/split/"frames.csv")
    ids=defaultdict(list)
    for r in data:
        if int(r["strong"]):ids[r["route"]].append(int(r["frame"]))
    if set(ids)!=set(rr):raise ValueError("Wrong selection of independent routes")
    jobs=[(rr[k],ids[k]) for k in sorted(rr)]
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context("spawn")) as workers:
        list(workers.map(render_route,jobs))
    records=[r for k in sorted(rr) for r in rows(ROOT/"routes"/(k+".csv"))]
    expected={(k,j) for k in rr for j in ids[k]}
    if len(records)!=len(expected) or {(r["route"],int(r["frame"])) for r in records}!=expected:raise ValueError(split)
    return records


def build():
    check()
    train=collect("train")
    lock=dict(protocol=digest(ROOT/"protocol.txt"),train_frames=len(train),train_families=len({r["family"] for r in train}),
              **{k:float(np.quantile([float(r[k]) for r in train],.8)) for k in FIELDS})
    path=ROOT/"thresholds.json"
    if path.exists() and read(path)!=lock:raise ValueError("Visibility definition changed")
    save_json(path,lock)
    validation=collect("development_validation")
    coverage=[]
    for split,records in (("train",train),("development_validation",validation)):
        for r in records:
            for field in FIELDS:r["high_"+field]=int(float(r[field])>lock[field])
        write_rows(ROOT/(split+"-frames.csv"),records)
        for group,part in subsets(records).items():
            if not part:continue
            families=sorted({r["family"] for r in part})
            def average(field, population):
                by=defaultdict(list)
                for r in population:by[r["family"]].append(float(r[field]))
                return np.mean([np.mean(v) for v in by.values()]) if by else ""
            fine=[r for r in part if r["occluded48"]!=""]
            coverage.append(dict(split=split,group=group,frames=len(part),routes=len({r["route"] for r in part}),families=len(families),
                                 occluded=average("occluded",part),outside=average("outside",part),fine_frames=len(fine),
                                 fine_families=len({r["family"] for r in fine}),occluded5_matched=average("occluded",fine),
                                 occluded48=average("occluded48",fine),outside5_matched=average("outside",fine),outside48=average("outside48",fine)))
    write_rows(ROOT/"coverage.csv",coverage)


def subsets(records):
    out={"all":records}
    for field in FIELDS:
        for selected,prefix in ((1,"high_"),(0,"other_")):
            out[prefix+field]=[r for r in records if int(r["high_"+field])==selected]
    return out


def evaluate():
    records=rows(ROOT/"development_validation-frames.csv")
    subjects={}
    for name in ("calibration","long-budget","ground-optics"):
        dest=HERE/name/"maneuver-validation"
        subjects[name]={a:load_frames(dest/((a if name=="ground-optics" else name+"-usr-"+a)+".csv")) for a in ARMS}
    keys={(r["family"],r["route"],r["frame"]) for r in records}
    if any(set(col)!=keys for subjects_by_arm in subjects.values() for col in subjects_by_arm.values()):raise ValueError("Restored frame roster")
    results=[]
    for group,part in subsets(records).items():
        kk=[(r["family"],r["route"],r["frame"]) for r in part]
        if not kk:continue
        def add(model1,arm1,model2,arm2):
            cols=[{k:subjects[model][arm][k] for k in kk} for model,arm in ((model1,arm1),(model2,arm2))]
            effect=compare(*cols)
            if effect["families"]<2:effect["low"]=effect["high"]=""
            results.append(dict(group=group,model_before=model1,base=arm1,model_after=model2,arm=arm2,**effect))
        for name in subjects:
            for a,b in PAIRS:add(name,a,name,b)
        for arm in ARMS:add("calibration",arm,"ground-optics",arm)
    write_rows(ROOT/"gains.csv",results)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("smoke","all","evaluate"))
    phase=p.parse_args().phase
    if phase=="smoke":check()
    else:
        if phase=="all":build()
        evaluate()
        from shutter_interactions import measure
        measure()
        from followup_jobs import publish
        publish()

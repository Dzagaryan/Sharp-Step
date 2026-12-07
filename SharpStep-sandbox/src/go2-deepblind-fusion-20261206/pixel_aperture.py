"""Re-render the same strong exposures with a finite pixel aperture and score identical weights."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing
from pathlib import Path
import subprocess

import numpy as np
from crossed_exposures import setup, reference
from convergence_validation import compare, load_frames, PAIRS
from data import noisy, read
from development_inputs import DevelopmentInputs, roles
from screen import configure, SEEDS
from selection import digest
from study_data import HERE, ARMS, save_json, write_rows
import clearance

ROOT = HERE / "pixel-aperture"
CAMERAS = ("point", "area", "area_shared_noise")
TARGETS = ("point", "area")
RECIPE = "long__usr"


def radiance(scene, position, rotation, poses, size):
    lens = scene.lens.copy()
    sharp = np.zeros_like(scene.linear, dtype=np.float64)
    exposure = np.zeros_like(sharp)
    offsets = (np.arange(size) + .5) / size - .5
    try:
        for dy in offsets:
            for dx in offsets:
                scene.lens[2:] = lens[2:] - (dx, dy)
                scene.paint(position, rotation)
                sharp += scene.linear
                exposure += clearance.imaging.kernel(scene, *poses)
    finally:
        scene.lens[:] = lens
    return sharp / size ** 2, exposure / size ** 2


def mse(a, b):
    return float(np.mean(np.square(a.astype("f8") - b.astype("f8"))))


def render_route(spec):
    route, ids = spec
    key = route["key"]
    dest = ROOT / "routes" / key
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "ready.json").is_file():
        return
    pose, centers, pos, rotation, scene = setup(route)
    original, ref = reference(route)
    arrays = {tag: np.lib.format.open_memmap(dest / (tag + ".partial.npy"),mode="w+",
              dtype="u1",shape=(len(ids),216,384,3)) for tag in ("area", "area_shared_noise", "target")}
    rows = []
    encode = clearance.imaging.render.to_uint8
    for n, j in enumerate(ids):
        t, _ = clearance.imaging.render.quadrature(centers[j:j+1], 20, 48)
        poses = pose(t[0])
        scene.paint(pos[j], rotation[j])
        y = encode(scene.linear)
        clean = clearance.imaging.kernel(scene, *poses)
        np.testing.assert_array_equal(y, ref[j])
        np.testing.assert_array_equal(noisy(clean, route["scene"], j), original[j])
        ys, xs = radiance(scene, pos[j], rotation[j], poses, 2)
        target = encode(ys)
        arrays["target"][n] = target
        arrays["area"][n] = noisy(xs, route["scene"], j)
        arrays["area_shared_noise"][n] = encode(xs + (original[j].astype(float)/255 - clean))
        row = dict(family=route["family"],route=key,frame=j,ordinal=n,
                   target_difference=mse(y,target),clean_exposure_difference=mse(clean*255,xs*255),
                   recorded_noise_mse=mse(clean*255,original[j]),fine_target_mse="",fine_exposure_mse="")
        if n % 10 == 0:
            yf, xf = radiance(scene, pos[j], rotation[j], poses, 4)
            row.update(fine_target_mse=mse(target,encode(yf)),fine_exposure_mse=mse(xs*255,xf*255))
        rows.append(row)
    for tag,a in arrays.items():
        a.flush()
        (dest / (tag + ".partial.npy")).replace(dest / (tag + ".npy"))
    write_rows(dest / "frames.csv", rows)
    save_json(dest / "ready.json",dict(frames=len(ids),original_replays=len(ids)))
    print(key,len(ids),flush=True)


def design():
    records = read(HERE / "maneuvers/routes.json")
    by_route = {}
    with (HERE / "ground-plane/development_validation/frames.csv").open() as stream:
        for row in csv.DictReader(stream):
            if int(row["strong"]):
                by_route.setdefault(row["route"], []).append(int(row["frame"]))
    jobs = [(r, sorted(by_route[r["key"]])) for r in records if r["family"] in roles()["development_validation"]]
    if len(jobs)!=12 or len(by_route)!=12 or sum(len(ids) for _,ids in jobs)!=1155:
        raise ValueError("Incomplete strong validation population")
    return jobs


def generate():
    jobs = design()
    from campaign_models import folder
    weights = {tag:digest(folder(RECIPE,tag,SEEDS[0])/"best.pt") for tag in ARMS}
    lock = dict(weights=weights,protocol=digest(ROOT/"protocol.txt"),frame_ids={r["key"]:ids for r,ids in jobs})
    if (ROOT/"registration.json").exists() and read(ROOT/"registration.json")!=lock:
        raise ValueError("Registered comparison changed")
    save_json(ROOT/"registration.json",lock)
    with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context("spawn")) as workers:
        list(workers.map(render_route,jobs))
    rows = []
    for r, ids in jobs:
        dest=ROOT/"routes"/r["key"]
        with (dest/"frames.csv").open() as stream:part=list(csv.DictReader(stream))
        if [int(v["frame"]) for v in part]!=ids:raise ValueError(r["key"])
        rows.extend(part)
    write_rows(ROOT/"optical-frames.csv",rows)
    summary=[]
    for field in ("target_difference","clean_exposure_difference","recorded_noise_mse","fine_target_mse","fine_exposure_mse"):
        keep=[r for r in rows if r[field]!=""]
        mean=lambda f:np.mean([float(r[field]) for r in keep if r["family"]==f])
        families=sorted({r["family"] for r in keep})
        summary.append(dict(quantity=field,frames=len(keep),families=len(families),mse=np.mean([mean(f) for f in families])))
    write_rows(ROOT/"optics.csv",summary)


def evaluate():
    import torch
    from campaign_models import network,folder
    from followup_jobs import wait_for
    wait_for(lambda:int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).splitlines()[0])>=5500)
    configure()
    data=DevelopmentInputs("development_validation")
    by_key={r.r["key"]:i for i,r in enumerate(data.routes)}
    cache={};lookup={}
    for route,ids in design():
        key=route["key"];d=ROOT/"routes"/key
        cache[key]={s:np.load(d/(s+".npy"),mmap_mode="r") for s in ("area","area_shared_noise","target")}
        lookup.update({(by_key[key],j):(key,n) for n,j in enumerate(ids)})
    if set(lookup)!=set(data.new_hard):raise ValueError("Mismatched validation rows")
    lock=read(ROOT/"registration.json")
    def tensor(items):
        return torch.as_tensor(np.stack(items),device="cuda").permute(0,3,1,2).float()
    with torch.inference_mode():
        for arm in ARMS:
            dest=ROOT/(arm+"-frames.csv")
            if digest(folder(RECIPE,arm,SEEDS[0])/"best.pt")!=lock["weights"][arm]:raise ValueError(arm)
            if dest.is_file():continue
            net=network(RECIPE,arm,SEEDS[0]);rows=[]
            native=load_frames(HERE/"long-budget/maneuver-validation"/("long-budget-usr-"+arm+".csv"))
            for off in range(0,len(data.new_hard),4):
                keys=data.new_hard[off:off+4]
                pairs=[lookup[k] for k in keys]
                args,ref=data.batch([(*k,0,0) for k in keys],arm)
                true_point=ref.mul(255).round()
                true_area=tensor([cache[key]["target"][n] for key,n in pairs])
                diff=(true_area-true_point).double()
                for camera in CAMERAS:
                    x=args[0] if camera=="point" else tensor([cache[key][camera][n] for key,n in pairs])/255
                    y=net(x,*args[1:]).clamp(0,1).mul(255).round()
                    error=(y-true_area).double()
                    mean=lambda z:z.mean((1,2,3))
                    mse_point=mean((y-true_point).double().square())
                    mse_area=mean(error.square());texture=mean(diff.square());cross=2*mean(error*diff)
                    torch.testing.assert_close(mse_point,mse_area+texture+cross,rtol=0,atol=1.e-9)
                    measures=torch.stack((mse_point,mse_area,texture,cross),1).tolist()
                    # Historical score() reduced squared RGB8 errors in float32 on the same GPU.
                    replay=(y-true_point).square().mean((1,2,3)).tolist() if camera=="point" else [None]*len(keys)
                    for (i,j),m,archived_scale in zip(keys,measures,replay):
                        r=data.routes[i].r
                        if camera=="point" and abs(archived_scale-native[r["family"],r["key"],str(j)])>.02:
                            raise ValueError(("Archived MSE replay",arm,r["key"],j,archived_scale,native[r["family"],r["key"],str(j)]))
                        rows.append(dict(family=r["family"],route=r["key"],frame=j,camera=camera,
                                         point=m[0],area=m[1],target_difference=m[2],cross_term=m[3]))
            write_rows(dest,rows);del net
            print(arm,len(rows),flush=True)


def summarize():
    tables={}
    for arm in ARMS:
        with (ROOT/(arm+"-frames.csv")).open() as stream:records=list(csv.DictReader(stream))
        for camera in CAMERAS:
            for target in TARGETS:
                tables[arm,camera,target]={(r["family"],r["route"],r["frame"]):float(r[target]) for r in records if r["camera"]==camera}
    summaries=[];interactions=[]
    for a,b in PAIRS:
        refs=[]
        for camera in CAMERAS:
            for target in TARGETS:
                before=tables[a,camera,target];after=tables[b,camera,target]
                value=compare(before,after)
                summaries.append(dict(camera=camera,target=target,base=a,arm=b,**value))
                if (camera,target) in (("point","point"),("area","area"),("area_shared_noise","area")):
                    fam=sorted({key[0] for key in before})
                    refs.append(np.array([[np.mean([v for key,v in s.items() if key[0]==f]) for s in (before,after)] for f in fam]))
        rng=np.random.default_rng(126206);draws=rng.integers(len(fam),size=(20000,len(fam)))
        def gain(x):
            return 100*(1-x[...,1]/x[...,0])
        for camera,v in zip(CAMERAS[1:],refs[1:]):
            effect=gain(v.mean(0))-gain(refs[0].mean(0))
            samples=gain(v[draws].mean(1))-gain(refs[0][draws].mean(1))
            lo,hi=np.quantile(samples,[.025,.975])
            interactions.append(dict(camera=camera,base=a,arm=b,frames=len(before),families=len(fam),difference_pp=effect,low=lo,high=hi))
    replay=[]
    for arm in ARMS:
        reference=load_frames(HERE/"long-budget/maneuver-validation"/("long-budget-usr-"+arm+".csv"))
        observed=tables[arm,"point","point"]
        if reference.keys()!=observed.keys():raise ValueError("Archived coverage changed")
        errors=np.array([abs(v-reference[k]) for k,v in observed.items()])
        replay.append(dict(arm=arm,frames=len(errors),mean_abs_mse_error=errors.mean(),max_abs_mse_error=errors.max()))
        if errors.mean()>.0001 or errors.max()>.02:raise ValueError(("Archived aggregate replay",arm,replay[-1]))
    write_rows(ROOT/"native-replay.csv",replay)
    write_rows(ROOT/"gains.csv",summaries);write_rows(ROOT/"interactions.csv",interactions)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("step",choices=("generate","evaluate","summarize","all"))
    step=p.parse_args().step
    for name,fn in (("generate",generate),("evaluate",evaluate),("summarize",summarize)):
        if step in ("all",name):fn()
    if step=="all":
        from followup_jobs import publish
        publish()

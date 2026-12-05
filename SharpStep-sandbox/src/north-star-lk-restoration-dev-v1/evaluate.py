"""Compare complete unseen-by-fit restoration outputs using the registered 12-frame Go2 scorer."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t
import torch

# The archived scorer imports its own restoration/model.py.
import importlib.util
head_spec = importlib.util.spec_from_file_location("sharpstep_lk_residual", Path(__file__).with_name("model.py"))
head = importlib.util.module_from_spec(head_spec)
head_spec.loader.exec_module(head)
Restoration = head.Restoration

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
REFERENCE = RUNS/"north-star-window-policy-v1"
OPTICAL = RUNS/"north-star-window-optics-v1"/"cases"
sys.path[:0] = [str(ROOT.parents[1]/"restoration"), str(ROOT.parents[1])]
from evaluate_feature_tracks import reference_tracks, follow_tracks, grayscale
import cv2

ARMS = ("S","C_active","F2","F8")
MODES = ("raw","photon","color","lk")
METRICS = ("epe","retention","full","crop")


def read(path):
    return json.loads(path.read_text())


def load_model(name):
    model = Restoration().eval()
    with np.load(ROOT/f"{name}.npz") as z:
        model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files})
    return model


@torch.inference_mode()
def recover(model, raw, wiener, ms):
    def as_tensor(batch):
        return torch.from_numpy(batch).permute(0,3,1,2).float()/255.
    frames = []
    for j in range(0,len(raw),3):
        a = as_tensor(raw[j:j+3])
        b = as_tensor(wiener[j:j+3])
        v = model(a,b,torch.full((len(a),),float(ms)))
        frames.append(v.mul(255).round().to(torch.uint8).permute(0,2,3,1).numpy())
    return np.concatenate(frames)


def psnr(image, truth):
    err = (image.astype("f4")-truth)**2
    def db(area):
        return 10*np.log10(255**2/area.mean(axis=(1,2,3),dtype="f8"))
    return np.stack((db(err),db(err[:,8:-8,8:-8])),axis=1)


def score(path, models):
    name = path.stem
    reference = read(REFERENCE/"scores"/(name+".json"))["windows"]["36"]
    schedule = read(REFERENCE/"schedules"/(name+".json"))["rows"][6:18]
    with np.load(path) as z:
        ids = z["frame_id"][6:18]
        np.testing.assert_array_equal(ids,np.arange(36,48))
        sh, depth, pos, rot = [z[k][6:18] for k in ("sharp","depth","position","rotation")]
        controls = {(m,ms):z[f"{m}{ms}"][6:18] for m in ("raw","photon") for ms in (2,8)}
        scene = int(np.asarray(z["scene_seed"]).item())
    gt = grayscale(sh)
    truth, num, _ = reference_tracks(gt[0],depth,pos,rot,max_depth=1.)
    mask = follow_tracks(gt,truth,2.)[0][-1] if truth.shape[1] else np.zeros(0,bool)
    assert (num,truth.shape[1],int(mask.sum())) == (reference["candidates"],reference["geometric"],reference["eligible"])
    for key,model in models.items():
        for ms in (2,8):
            controls[key,ms] = recover(model,controls["raw",ms],controls["photon",ms],ms)
    light = {k:psnr(v,sh) for k,v in controls.items()}
    grays = {k:grayscale(v) for k,v in controls.items()}
    auth = {f"{m}/{ms}":hashlib.sha256(a.tobytes()).hexdigest() for (m,ms),a in controls.items()}
    arms = {}
    for arm in ARMS:
        choices = [row["choices"][arm]["ms"] for row in schedule]
        for mode in MODES:
            seq = [grays[mode,ms][i] for i,ms in enumerate(choices)]
            full,crop = np.mean([light[mode,ms][i] for i,ms in enumerate(choices)],axis=0)
            if mask.any():
                alive,err = follow_tracks(seq,truth,2.)
                values = np.clip(np.nan_to_num(err[-1,mask]/2.,nan=2.),0.,2.)
                epe, keep = float(np.mean(values,dtype="f8")), float(np.mean(alive[-1,mask]))
            else:
                epe,keep = None,None
            row = dict(epe=epe,retention=keep,full=float(full),crop=float(crop))
            arms[f"{arm}/{mode}"] = row
            if mode in ("raw","photon"):
                for k in METRICS:
                    a,b = row[k], reference["arms"][f"{arm}_{mode}"][k]
                    if a is None:
                        assert b is None
                    else:
                        np.testing.assert_allclose(a,b,atol=2e-7,rtol=0)
    return dict(scene=scene,eligible=int(mask.sum()),image_digests=auth,arms=arms)


def delta(route_means,first,second,m,comparisons=1):
    a = [rows[first][m] for rows in route_means.values()]
    b = [rows[second][m] for rows in route_means.values()]
    sign = -1 if m=="epe" else 1
    d = sign*(np.asarray(a)-np.asarray(b))
    se = d.std(ddof=1)/math.sqrt(len(d))
    mean = d.mean()
    spread = t.ppf(.975,len(d)-1)*se
    return dict(mean=float(mean),ci95=[float(mean-spread),float(mean+spread)],
                lower=float(mean-t.ppf(1-.05/comparisons,len(d)-1)*se))


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    models={name:load_model(name) for name in ("color","lk")}
    cases={path.stem:score(path,models) for path in sorted(OPTICAL.glob("confirm-*.npz"))}
    train_scenes={x["scene"] for x in read(ROOT/"train-sources.json")["routes"]}
    assert len(cases)==36 and all(v["eligible"]>0 and v["scene"] not in train_scenes for v in cases.values())
    states=sorted({k.rsplit("-",1)[0] for k in cases})
    assert len(states)==12 and len({v["scene"] for v in cases.values()})==12
    route_means={}
    for s in states:
        rows = [cases[f"{s}-{d}"]["arms"] for d in ("negative","positive","hold")]
        route_means[s] = {k:{m:float(np.mean([r[k][m] for r in rows])) for m in METRICS} for k in rows[0]}
    names=list(next(iter(route_means.values())))
    means={k:{m:float(np.mean([r[k][m] for r in route_means.values()])) for m in METRICS} for k in names}
    rivals=[f"{a}/{mode}" for a in ("S","F2","F8") for mode in MODES]
    target="C_active/lk"
    gains={k:{m:delta(route_means,target,k,m,len(rivals)) for m in METRICS} for k in rivals}
    pairs=[(f"{a}/lk",f"{a}/{mode}") for a in ARMS for mode in ("photon","color")]
    pairs+=[(f"C_active/{m}",f"S/{m}") for m in MODES]
    extra={f"{a} vs {b}":{m:delta(route_means,a,b,m) for m in METRICS} for a,b in pairs}
    best=min(rivals,key=lambda k:means[k]["epe"])
    out=dict(cases=cases,route_means=route_means,means=means,competitors=rivals,target=target,gains=gains,
             best_epe=best,within=extra,min_simultaneous_epe_bound=min(g["epe"]["lower"] for g in gains.values()),
             passes_registered_epe=all(g["epe"]["lower"]>=.020 for g in gains.values()),
             support=dict(routes=12,branches=36,points=sum(c["eligible"] for c in cases.values())))
    (ROOT/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

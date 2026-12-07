"""Full-stream, paired comparisons of successive input sets on the same DeepBlind architecture."""
import csv
import tempfile
from pathlib import Path

import numpy as np
import torch

from envrun import ROOT
from bank import FLAGS, encode, motion_maps, source_for
from data import read
from deploy import Restorer, inference_config
from evaluate_study import metrics
from fit_study import where
from lock_selection import sha
from publish_results import ARCH, INPUTS
from summary_stats import save_rows


@torch.inference_mode()
def score_missing_startup(split, arch, arm, seed, routes, lock):
    """Use the archived eight-frame batch, normalization, flags and RGB8 scoring."""
    target = ROOT / "cold-scores" / split / f"{arch}-{arm}.{seed}.native.csv"
    if target.exists():
        return
    assert sha(where(arch, arm, seed) / "best.pt") == lock["checkpoint_hashes"][arch+"-"+arm][str(seed)]
    inference_config()
    restorer = Restorer(arch, arm, seed)
    flags = FLAGS["on" if arm == "D" else "off"]
    depths = arch == "inverse"
    def tensor(array):
        return torch.as_tensor(array, device="cuda", dtype=torch.float32)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        with staged.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["family","route","kind","frame","strength","strong","change","mse","psnr","ssim"])
            for route in routes:
                with np.load(source_for(split) / "coldstart" / (route["key"] + ".npz")) as z:
                    s, c = z["s"], z["c"]
                    n = len(s)
                    if restorer.predictor is None:
                        maps = np.tile(np.eye(3, dtype="f4"), (n,3,9,1,1) if depths else (n,9,1,1))
                    else:
                        maps = motion_maps(restorer.predictor(s,c,z["gyro"],flags), depths)
                    s, c, delta = encode(s, c, restorer.stats, arm, flags)
                    img, sharp = [tensor(z[key]).permute(0,3,1,2)/255 for key in ("x","y")]
                    pred = restorer.model(img,tensor(np.zeros((n,2))),tensor(maps),tensor(s),tensor(c),tensor(delta))
                    scores = zip(*metrics(pred, sharp, True))
                    for j, (mse, psnr, ssim) in enumerate(scores):
                        strength = z["strength"][j]
                        out.writerow([route["family"],route["key"],route["kind"],j,strength,int(strength>=4.37),int(z["change"][j]),mse,psnr,ssim])
        staged.replace(target)


def summarize(split, lock):
    arch = lock["selected"]["C"]
    routes = read(source_for(split)/"routes.json")
    expected = {(r["key"], j) for r in routes for j in range(150)}
    keys = sorted(expected)
    metadata = None
    arm_means = []
    for arm in "ABCD":
        runs = []
        for seed in lock["seeds"]:
            score_missing_startup(split, arch, arm, seed, routes, lock)
            scores, groups = {}, {}
            for folder in ("scores","cold-scores"):
                path = ROOT / folder / split / f"{arch}-{arm}.{seed}.native.csv"
                with path.open(newline="") as stream:
                    for r in csv.DictReader(stream):
                        key = r["route"], int(r["frame"])
                        assert key not in scores, (path,key)
                        scores[key] = float(r["mse"])
                        groups[key] = (r["family"], r["strong"]=="1", r["change"]=="1")
            assert set(scores) == expected
            if metadata is None:
                metadata = groups
            assert groups == metadata
            runs.append([scores[k] for k in keys])
        arm_means.append(np.mean(runs,axis=0))
    mse = np.array(arm_means)
    assert np.isfinite(mse).all()
    family, strong, change = map(np.asarray, zip(*(metadata[k] for k in keys)))
    route_ids = np.array([k[0] for k in keys])
    out = []
    for group, mask in (("strong",strong), ("quiet",~strong), ("all",np.ones_like(strong)),
                        ("change",change), ("strong_change",strong & change)):
        ids = np.unique(family[mask])
        means = np.stack([mse[:,mask & (family==f)].mean(1) for f in ids],axis=1)
        draws = np.random.default_rng(128886).integers(len(ids),size=(20000,len(ids)))
        for i, (base, new) in enumerate(zip("ABC","BCD")):
            x,y = means[i+1], means[i]
            low,high = np.percentile(100*(1-x[draws].mean(1)/y[draws].mean(1)),[2.5,97.5])
            out.append(dict(split=split,group=group,model="DeepBlind",architecture=ARCH[arch],
                            reference_inputs=INPUTS[base],new_inputs=INPUTS[new],output="Резкая RGB-картинка",
                            comparison=new+"_vs_"+base,frames=int(mask.sum()),routes=len(np.unique(route_ids[mask])),
                            families=len(ids),mse_ref=y.mean(),mse_new=x.mean(),gain=100*(1-x.mean()/y.mean()),low=low,high=high))
    return out


def build(lock):
    rows = [r for split in lock["cohorts"] for r in summarize(split,lock)]
    save_rows(ROOT/"results/matched-route-inputs.csv",rows)
    return {(r["split"],r["group"],r["comparison"]):r for r in rows}


if __name__ == "__main__":
    build(read(ROOT/"freeze.json"))

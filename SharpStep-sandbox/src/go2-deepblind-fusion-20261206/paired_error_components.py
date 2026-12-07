"""Decompose single-frame restoration error across two exposures of the same sharp image."""
from collections import defaultdict
import csv
import numpy as np
import torch
from campaign_models import network, predict
from convergence_validation import PAIRS
from data import read
from development_inputs import DevelopmentInputs
from screen import SEEDS, configure
from study_data import ARMS, HERE, write_rows

ROOT = HERE / "paired-errors"
SOURCE = HERE / "matched-motion-validation"
RECIPE = "long__usr"
KEYS = ("average_mse", "common_mse", "difference_mse")

def cases(data):
    routes = {route.r["key"]: i for i, route in enumerate(data.routes)}
    strong = set(data.new_hard)
    result = []
    images = {}
    for pair in read(SOURCE / "design.json")["routes"]:
        i, n = routes[pair["motion"]], routes[pair["scene"]]
        folder = SOURCE / "images" / pair["motion"]
        if read(folder / "ready.json")["native_fallback"]:
            raise ValueError(f"Unmatched exposures in {folder}")
        images[i] = tuple(np.load(folder / f"{tag}.npy", mmap_mode="r") for tag in ("x", "y"))
        for j in range(150):
            if (i, j) in strong:
                k = (j + pair["shift"]) % 150
                np.testing.assert_array_equal(images[i][1][j], data.routes[n].y[k])
                result.append((i, j, n, k, (n, k) in strong))
    if len(result) != len(strong):
        raise ValueError("Missing validation pairs")
    return result, images

@torch.inference_mode()
def evaluate():
    configure()
    data = DevelopmentInputs("development_validation")
    frames, images = cases(data)
    for arm in ("input", *ARMS):
        dest = ROOT / (arm + "-frames.csv")
        if dest.exists():
            continue
        model = None if arm == "input" else network(RECIPE, arm, SEEDS[0])
        records = []
        for start in range(0, len(frames), 4):
            chunk = frames[start:start + 4]
            alt = [(i, j, 0, 0) for i, j, n, k, strong in chunk]
            nat = [(n, k, 0, 0) for i, j, n, k, strong in chunk]
            args, target = data.batch(alt + nat, "rgb" if arm == "input" else arm)
            other = torch.as_tensor(np.stack([images[i][0][j] for i,j,_,_,_ in chunk]), device=target.device)
            args[0][:len(chunk)] = other.permute(0,3,1,2).float() / 255
            restored = args[0] if model is None else predict(RECIPE, model, args)
            a, b = restored.mul(255).clamp(0,255).round().chunk(2)
            sharp = target[len(chunk):].mul(255).round()
            e1, e2 = a-sharp, b-sharp
            def energy(x):return x.square().mean((1,2,3), dtype=torch.float64)
            synthetic, natural = energy(e1), energy(e2)
            avg, common, difference = (synthetic+natural)/2, energy((e1+e2)/2), energy((e1-e2)/2)
            torch.testing.assert_close(avg, common+difference, atol=1e-10, rtol=0)
            for case, values in zip(chunk, torch.stack((avg,common,difference,synthetic,natural),1).tolist()):
                i,j,n,k,both = case
                motion, center = data.routes[i].r, data.routes[n].r
                records.append(dict(arm=arm, motion=motion["key"], family=motion["family"], frame=j,
                                    scene=center["key"], scene_family=center["family"], scene_frame=k,
                                    both_strong=int(both), **dict(zip((*KEYS,"crossed_mse","natural_mse"),values))))
        write_rows(dest,records)
        print(arm, len(records), flush=True)

def summarize():
    arms = ("input", *ARMS)
    summary, effects = [], []
    for group in ("selected_strong","both_strong"):
        values = {}
        reference = None
        for arm in arms:
            with (ROOT / (arm+"-frames.csv")).open() as stream:
                records = [r for r in csv.DictReader(stream) if group=="selected_strong" or int(r["both_strong"])]
            keys = {(r["motion"],r["frame"],r["scene"],r["scene_frame"]) for r in records}
            if len(keys) != len(records) or (reference is not None and keys != reference):
                raise ValueError((group,arm))
            reference=keys
            by_family = defaultdict(list)
            clusters = defaultdict(set)
            for r in records:
                by_family[r["family"]].append([float(r[k]) for k in KEYS])
                pair = tuple(sorted((r["family"],r["scene_family"])))
                clusters[pair].add(r["family"])
            if len(clusters)!=3 or any(set(pair)!=members for pair,members in clusters.items()):
                raise ValueError(clusters)
            values[arm] = np.stack([np.mean([np.mean(by_family[f],axis=0) for f in pair],axis=0) for pair in sorted(clusters)])
            total,common,difference = values[arm].mean(0)
            summary.append(dict(group=group,arm=arm,frames=len(records),independent_pairs=len(clusters),
                                average_mse=total,common_mse=common,difference_mse=difference,common_pct=100*common/total))
        boot = np.random.default_rng(126206).integers(len(clusters),size=(20000,len(clusters)))
        for base,new in PAIRS:
            reductions = values[base]-values[new]
            avg=reductions.mean(0)
            np.testing.assert_allclose(avg[0],avg[1]+avg[2],rtol=0,atol=1e-10)
            bounds=np.quantile(reductions[boot].mean(1),(.025,.975),axis=0)
            for i,metric in enumerate(KEYS):
                effects.append(dict(group=group,base=base,arm=new,component=metric,reduction=avg[i],
                                    low=bounds[0,i],high=bounds[1,i],frames=len(records),independent_pairs=len(clusters)))
    write_rows(ROOT/"metrics.csv",summary)
    write_rows(ROOT/"effects.csv",effects)

if __name__=="__main__":
    evaluate()
    summarize()

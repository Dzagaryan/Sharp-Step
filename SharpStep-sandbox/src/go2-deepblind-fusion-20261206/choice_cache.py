"""Reproduce the strongest frozen RGB comparator from the original full images before learning local candidates."""
from collections import defaultdict
import argparse
import numpy as np
import torch

from campaign_models import folder, network, predict
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from screen import configure, SEEDS
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows
from data import read

ROOT=HERE/"sharp-hypotheses"
SEED=SEEDS[0]
ANCHOR=read(HERE/"round2/freeze.json")["rgb_baseline_recipe"]
COUNTS={"train":2376,"historical":87,"validation":1155}


def original(split):
    if split=="historical":
        data=GeometryInputs("validation")
        return data,data.hard
    data=DevelopmentInputs("train" if split=="train" else "development_validation")
    return data,data.new_hard


@torch.inference_mode()
def acquire():
    configure()
    weights=folder(ANCHOR,"rgb",SEED)/"best.pt"
    lock=dict(recipe=ANCHOR,weights=str(weights.relative_to(HERE)),sha256=digest(weights),
              code=digest(HERE/"choice_cache.py"),protocol=digest(ROOT/"protocol.txt"),selection=digest(HERE/"round2/freeze.json"))
    if (ROOT/"anchor.json").exists() and read(ROOT/"anchor.json")!=lock:raise ValueError("Frozen RGB reference changed")
    save_json(ROOT/"anchor.json",lock)
    model=network(ANCHOR,"rgb",SEED)
    for split in ("train","historical","validation"):
        dest=ROOT/"cache"/split
        if (dest/"complete.json").is_file():continue
        data,ids=original(split)
        if len(ids)!=COUNTS[split]:raise ValueError((split,len(ids)))
        groups=defaultdict(list)
        for i,j in ids:groups[i].append(j)
        manifest=[]
        for i,js in groups.items():
            r=data.routes[i].r;sub=dest/r["key"];sub.mkdir(parents=True,exist_ok=True)
            if not (sub/"frames.csv").is_file():
                values=np.lib.format.open_memmap(sub/"rgb.partial.npy",mode="w+",shape=(len(js),216,384,3),dtype="u1")
                records=[]
                for off in range(0,len(js),2):
                    batch=js[off:off+2]
                    args,target=data.batch([(i,j,0,0) for j in batch],"rgb")
                    output=predict(ANCHOR,model,args).clamp(0,1).mul(255).round()
                    mse=(output-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
                    values[off:off+len(batch)]=output.byte().permute(0,2,3,1).cpu().numpy()
                    for n,(j,v) in enumerate(zip(batch,mse,strict=True)):
                        records.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],ordinal=off+n,mse=v))
                values.flush();(sub/"rgb.partial.npy").replace(sub/"rgb.npy")
                write_rows(sub/"frames.csv",records)
                print(split,r["key"],len(js),flush=True)
            manifest.extend(rows(sub/"frames.csv"))
        if len({(r["route"],r["frame"]) for r in manifest})!=COUNTS[split]:raise ValueError(split)
        write_rows(dest/"frames.csv",manifest)
        families=sorted({r["family"] for r in manifest})
        mse=np.mean([np.mean([float(r["mse"]) for r in manifest if r["family"]==f]) for f in families])
        if split=="validation":
            check=read(HERE/"ground-regions/registration.json")
            if check["baseline"]!=ANCHOR or check["rgb_weights"]!=lock["sha256"]:raise ValueError("RGB reference identity")
            benchmark={(r["family"],r["route"],r["frame"]):float(r["mse"])
                       for path in (HERE/"ground-regions/routes").glob("*.csv") for r in rows(path) if r["condition"]=="strong_rgb"}
            observed={(r["family"],r["route"],r["frame"]):float(r["mse"]) for r in manifest}
            if benchmark.keys()!=observed.keys():raise ValueError("Incomplete independent anchor replay")
            delta=np.array([observed[k]-v for k,v in benchmark.items()])
            if np.abs(delta).max()>.02 or np.abs(delta).mean()>.0005:raise ValueError("Cached RGB replay error")
            save_json(dest/"replay.json",dict(frames=len(delta),max_abs_delta=float(np.abs(delta).max()),mean_abs_delta=float(np.abs(delta).mean())))
            ref=next(r for r in rows(HERE/"ground-regions/learned-error-budget.csv") if r["baseline"]=="strong_rgb")
            np.testing.assert_allclose(mse,float(ref["full_mse"]),rtol=0,atol=.001)
        save_json(dest/"complete.json",dict(frames=len(manifest),families=len(families),mse=mse))
        del data


if __name__=="__main__":acquire()

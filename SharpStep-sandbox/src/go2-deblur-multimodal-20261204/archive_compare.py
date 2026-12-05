"""Reevaluate the original restorer and its paired exact/mixed motion fine-tunes."""
import argparse
import pickle
import sys
import time
import numpy as np
from data import HERE, RUNS, STORE, read, dump
sys.path.insert(0,str(RUNS/"trajectory-wiener-cnn-v1"))
from experiment import Restorer, restore
from calibrated import apply
import torch
from author_scores import score

def checkpoints():
    base=RUNS/"trajectory-wiener-cnn-v1"
    mixed=RUNS/"gs20-estimated-motion-training-v1"
    with (base/"strength.pkl").open("rb") as f: reg=pickle.load(f)["rapid"]
    paths={"original-cal":base/"rapid.pt",**{f"{arm}-{seed}":mixed/f"{arm}-{seed}.pt" for arm in ("exact","mixed") for seed in (6119,6120)}}
    for name,file in paths.items():
        net=Restorer().eval()
        net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
        yield name,net,reg if name=="original-cal" else None

def evaluate(split):
    if split=="test":assert (HERE/"selection.json").exists()
    rows=[r for r in read(HERE/"routes.json") if r["split"]==split]
    for name,net,reg in checkpoints():
        dest=HERE/f"archive-{split}-{name}.json"
        if dest.exists():continue
        records=[]
        from clearance import pixels
        for r in rows:
            d=STORE/r["key"];images=pixels(r) if split=="test" else d
            raw=np.load(images/"raw.npy",mmap_mode="r");ref=np.load(images/"sharp.npy",mmap_mode="r")
            with np.load(d/"predictions.npz") as f:paths=f["C"]
            for j,(img,y,path) in enumerate(zip(raw,ref,paths)):
                start=time.perf_counter()
                out=apply(net,reg,img,path,True) if reg is not None else restore(net,img,path,.02)
                ms=(time.perf_counter()-start)*1000
                records.append(dict(key=r["key"],frame=r["ids"][j],family=r["family"],kind=r["kind"],ms=ms,**score(out,y)))
        dump(dest,dict(model=name,split=split,parameters=sum(p.numel() for p in net.parameters()),records=records))
        print(name,len(records),flush=True)

if __name__=="__main__":
    torch.set_num_threads(2)
    parser=argparse.ArgumentParser();parser.add_argument("split",choices=("validation","test"))
    evaluate(parser.parse_args().split)

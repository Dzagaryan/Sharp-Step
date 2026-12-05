"""Write exact trainable parameter masks and digests for local reproducibility."""
import hashlib
from pathlib import Path
import numpy as np
from data import HERE,RUNS,read,dump
from models import Restoration
from freeze import sha
from trajectory import load

def run():
    select=read(HERE/"selection.json")
    with np.load(HERE/"normalization.npz") as f:ns=len(f["sm"]);nc=len(f["cm"])
    masks={}
    for key,c in select["candidates"].items():
        kind,arm,width=c["config"]
        m=Restoration(kind,arm,ns,nc,width);params={n:p.numel() for n,p in m.named_parameters()}
        assert sum(params.values())==c["parameters"]
        by={}
        for phase in c["phases"]:
            names=[n for n in params if phase=="full" or not n.startswith("base.")]
            count=sum(params[n] for n in names)
            assert count==read(HERE/"weights"/key/(phase+".json"))["trainable"]
            by[phase]=dict(parameter_names=names,count=count,sha256=sha(HERE/"weights"/key/(phase+".pt")))
        masks[key]=by
    dump(HERE/"results/trainable-parameters.json",masks)
    sources=[HERE/"author/nafnet/NAFNet-GoPro-width64.pth",RUNS/"sharpstep-campaign-20261128/modern-baseline/ckpt_gyroblur_synth_epoch_300.pt",RUNS/"go2-published-baselines.uqFOEQkd/DeepBlind.hdf5"]
    for folder in (RUNS/"trajectory-wiener-cnn-v1",RUNS/"gs20-estimated-motion-training-v1"):
        sources+=list(folder.glob("*.pt"))+[folder/"strength.pkl"]
    sources+=list((HERE/"predictors").glob("*.pt"))
    for m in select["main"].values():
        sources.append(HERE/"weights"/m/(select["candidates"][m]["phase"]+".pt"))
    sources+=list(HERE.glob("*.py"))+list(HERE.glob("*protocol*"))+[HERE/f for f in ("design.json","routes.json","selection.json","normalization.npz","run.sh","README.md")]
    dump(HERE/"results/manifest.json",{str(p.relative_to(RUNS)):sha(p) for p in sorted(set(sources))})
if __name__=="__main__":run()

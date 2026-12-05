"""Reevaluate development phase weights on the geometry-amended validation population."""
import hashlib
import time
import numpy as np
import torch
from data import HERE,read,dump
from clearance import ROOT,pixels
from training import configs,WEIGHTS,identifier,validate
from samples import Bank
from models import Restoration

def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def freeze():
    if (HERE/"selection.json").exists():return
    rows=read(HERE/"routes.json"); plan=read(ROOT/"plan.json")
    assert all((ROOT/r["key"]/"ready.json").exists() for r in rows if r["family"] in plan and plan[r["family"]])
    val=Bank("validation")
    for r,d in zip(val.rows,val.data):
        for k in ("raw","sharp"):d[k]=np.load(pixels(r)/(k+".npy"),mmap_mode="r")
    ranked={}
    for cfg in configs()+[("wiener",4,w) for w in (24,48,40)]:
        key=identifier(*cfg);loc=WEIGHTS/key
        orig=read(loc/"selected.json")
        model=Restoration(*cfg[:2],val.ns,val.nc,cfg[2]).eval().cuda()
        by={}
        for phase in orig["by_phase_val_mse"]:
            model.load_state_dict(torch.load(loc/(phase+".pt"),map_location="cpu",weights_only=True))
            by[phase]=validate(model,val,False)
        phase=min(by,key=by.get)
        ranked[key]=dict(config=cfg,phase=phase,validation_mse=by[phase],phases=by,sha256=sha(loc/(phase+".pt")),parameters=orig["total_parameters"])
        del model
    methods={k:k for k,v in ranked.items() if v["config"][0] in ("blind","naf","gyro")}
    own=min((k for k in ranked if ranked[k]["config"][0] in ("wiener","own")),key=lambda k:ranked[k]["validation_mse"])
    end=min((k for k in ranked if ranked[k]["config"][0].startswith("end")),key=lambda k:ranked[k]["validation_mse"])
    def winner(keys):return min(keys,key=lambda k:ranked[k]["validation_mse"])
    comp=winner(methods);rgb=winner([k for k in methods if ranked[k]["config"][1]==1])
    methods.update(SharpStep=own,EndToEnd=end)
    author={f:float(np.mean([x["mse"] for x in read(HERE/f"authors-validation-amended-{f}.json")["records"]])) for f in ("blind","gyro","naf")}
    dump(HERE/"selection.json",dict(candidates=ranked,main=methods,own=own,end=end,
          best_finetuned=comp,best_rgb=rgb,best_author=min(author,key=author.get),author_validation=author,
          best=winner(methods.values()),routes_sha256=sha(HERE/"routes.json"),amendment_sha256=sha(HERE/"clearance-protocol.txt")))
if __name__=="__main__":
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=True;freeze()

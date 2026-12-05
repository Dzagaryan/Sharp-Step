from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
import importlib.util
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
s_train=importlib.util.spec_from_file_location("benchmark_training",HERE/"train.py")
training=importlib.util.module_from_spec(s_train);s_train.loader.exec_module(training)
FiveFrames=training.FiveFrames;sigma_map=training.sigma_map

BASE=HERE.parent
sys.path.insert(0,str(BASE/"temporal-network"))
from inputs import previous,sequence
s=importlib.util.spec_from_file_location("benchmark_project_head",BASE/"temporal-network/evaluate.py")
ev=importlib.util.module_from_spec(s);s.loader.exec_module(ev)

@torch.inference_mode()
def predict(net,raw,l,ms,centered):
    x=torch.from_numpy(raw.copy()).permute(0,3,1,2).float()/255.
    sigma=sigma_map(x[None],torch.tensor([[l,ms]],dtype=torch.float32))[0]
    offset=2 if centered else 4
    indices=np.clip(np.arange(len(x))[:,None]+np.arange(5)-offset,0,len(x)-1)
    triples=[tuple(v[j:j+3]) for v in indices for j in range(3)]
    unique=list(dict.fromkeys(triples));cache={}
    for k in range(0,len(unique),2):
        chunk=unique[k:k+2];ix=np.asarray(chunk)
        estimate=net.first(x[ix],sigma[ix])
        cache.update(zip(chunk,estimate))
    ids=np.asarray(indices)[:,net.anchor:net.anchor+3]
    pred=[]
    for i in range(0,len(x),2):
        local=torch.stack([torch.stack([cache[v] for v in triples[3*j:3*j+3]]) for j in range(i,min(i+2,len(x)))])
        pred.extend(net.second(local,sigma[ids[i:i+2]]))
    return torch.stack(pred).mul(255).round().clamp(0,255).byte().permute(0,2,3,1).contiguous().numpy()

def jobs():
    native=BASE/"fast-confirm"
    rows=[]
    for spec in json.loads((native/"design.json").read_text())["clips"]:
        key=spec["clip_id"];root=native/"images"/key
        for start in json.loads((root/"complete.json").read_text())["windows"]:
            rows.append(("native",key+"_"+str(start),key,root/(str(start)+".npz")))
    for q in json.loads((BASE/"adaptive-restoration/design.json").read_text())["assignments"]:
        rows.append(("objects",q["key"],q["source"],BASE/"adaptive-restoration/images"/(q["key"]+".npz")))
    for path in sorted((BASE/"adaptive-restoration/robot-inputs").glob("*.npz")):
        rows.append(("robot",path.stem,path.stem.rsplit("_",1)[0],path))
    assert len(rows)==186
    return rows

def lane(job):
    rows,cores=job;os.sched_setaffinity(0,set(cores));torch.set_num_threads(len(cores));cv2.setNumThreads(1)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    nets={}
    for mode in ("causal","centered"):
        net=FiveFrames(mode=="centered").eval().to(memory_format=torch.channels_last)
        net.load_state_dict(torch.load(HERE/"weights"/mode/"step-4000.pt",weights_only=True,map_location="cpu"))
        nets[mode]=net
    competitors={}
    for mode,root in (("original",BASE/"temporal-network"),("mixed",BASE/"appearance-transfer")):
        ev.HERE=root
        competitors[mode]=ev.weights(841135,("video","motion"))
    for domain,key,source,path in rows:
        dst=HERE/"scores"/domain/(key+".json")
        if dst.is_file():
            continue
        with np.load(path) as z:
            sharp=z["sharp"][-12:];n=int(z["n_all"]) if "n_all" in z else 0
            result={}
            if domain=="native":
                with np.load(BASE/"fast-confirm/motion"/(source+".npz")) as trace:
                    clock,arr,gyro=previous.reference.sensors(trace)
            for l,ms in ((50,20),(200,12),(1000,8)):
                raw=z[f"raw_{l}_{ms}"][-12:];out={}
                for mode,model in nets.items():
                    out[mode]=predict(model,raw,l,ms,mode=="centered")
                if domain=="native":
                    picked="video" if l==50 else "motion";obs=sequence(raw,clock,arr,gyro,z["centers"][-12:],l,ms)
                    for tag,bank in competitors.items():
                        out[tag]=ev.output({picked:bank[picked]},obs,l,ms)[picked]
                vals={}
                for name,frames in out.items():
                    tr=None
                    if n:
                        gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in frames]
                        tr=previous.measure_trajectories(gray,z["truth"],n)
                    vals[name]=dict(rgb=previous.metric(frames,sharp),track=tr)
                result[l]=vals
        dst.parent.mkdir(exist_ok=True,parents=True)
        tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(dict(id=key,source=source,n=n,methods=result),allow_nan=False)+"\n")
        tmp.replace(dst);print(domain,key,flush=True)

if __name__=="__main__":
    for mode in ("causal","centered"):
        while not (HERE/"weights"/mode/"complete.json").is_file():
            time.sleep(2)
    rows=jobs();cores=((4,6),(8,10),(12,14),(16,17))
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(rows[i::len(cores)],c) for i,c in enumerate(cores)]))

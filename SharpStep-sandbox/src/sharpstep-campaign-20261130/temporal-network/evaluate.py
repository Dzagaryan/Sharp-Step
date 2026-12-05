"""Score matched full-resolution heads, with geometry used only after restoration."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import os
import time
import cv2
import numpy as np
import torch
from inputs import HERE,SRC,previous,sequence
from network import Restore

MODES=("rgb","video","motion","task")

def weights(seed,modes):
    bank={}
    for m in modes:
        model=Restore().eval().to(memory_format=torch.channels_last)
        model.load_state_dict(torch.load(HERE/"weights"/str(seed)/(m+".pt"),weights_only=True,map_location="cpu"))
        bank[m]=model
    return bank

@torch.inference_mode()
def output(bank, data, light, ms):
    x=torch.from_numpy(data).permute(0,3,1,2).to(torch.float32,memory_format=torch.channels_last)
    meta=x.new_tensor([light,ms]).expand(len(x),-1)
    ans={}
    for m,model in bank.items():
        parts=[model(a,b,m) for a,b in zip(x.split(4),meta.split(4))]
        v=torch.cat(parts)
        ans[m]=v.mul(255.).round().clamp(0,255).to(torch.uint8).permute(0,2,3,1).contiguous().numpy()
    return ans

def lane(payload):
    source,dest,clips,seed,choice,core=payload
    os.sched_setaffinity(0,{core,core+1})
    torch.set_num_threads(2)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    models=weights(seed,sorted({m for pairs in choice.values() for ms,m in pairs}))
    for spec in clips:
        key=spec["clip_id"]
        dst=dest/key
        src=source/"images"/key
        while stage_waits(source) and not (src/"complete.json").exists():
            time.sleep(1)
        windows=json.loads((src/"complete.json").read_text())["windows"]
        dst.mkdir(parents=True,exist_ok=True)
        if windows:
            with np.load(source/"motion"/(key+".npz")) as z:
                clock,arrival,gyro=previous.reference.sensors(z)
        for light,pairs in choice.items():
            target=dst/(str(light)+".json")
            if target.exists():
                continue
            rows={}
            for start in windows:
                methods={}
                with np.load(src/(str(start)+".npz")) as z:
                    sharp=z["sharp"][1:]
                    truth=z["truth"]
                    n=int(z["n_all"])
                    centers=z["centers"][1:]
                    for ms in sorted({x for x,_ in pairs}):
                        obs=sequence(z[f"raw_{light}_{ms}"][-12:],clock,arrival,gyro,centers,light,ms)
                        bank={m:models[m] for t,m in pairs if t==ms}
                        for m,v in output(bank,obs,light,ms).items():
                            gray=[cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY) for frame in v]
                            methods[f"{ms}-{m}"]=dict(rgb=previous.metric(v,sharp),
                                tracks=previous.measure_trajectories(gray,truth,n))
                rows[str(start)]=methods
            tmp=target.with_suffix(".tmp")
            previous.reference.write_json(tmp,dict(id=key,light=light,windows=rows))
            tmp.replace(target)
        print("evaluated",key,flush=True)

def stage_waits(source):
    return source.name=="restoration-confirm"

def main(stage,seed,cores):
    source=SRC if stage=="val" else HERE.parent/"restoration-confirm"
    dest=HERE/"evaluation"/stage/str(seed)
    clips=previous.reference.read(source/"design.json")["clips"]
    if stage=="val":
        clips=clips[30:]
        choice={l:[(s,m) for s in (4,8,12,20) for m in MODES] for l in (50,200,1000)}
    else:
        manifest=json.loads((source/"methods.json").read_text())
        choice={int(l):[(int(s),m) for s,m in options] for l,options in manifest["settings"][str(seed)].items()}
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(source,dest,clips[i::len(cores)],seed,choice,c) for i,c in enumerate(cores)]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["val","confirmation"])
    p.add_argument("--seed",type=int,default=841135)
    p.add_argument("--cores",default="0,4,8,12")
    a=p.parse_args()
    main(a.stage,a.seed,[int(x) for x in a.cores.split(",")])

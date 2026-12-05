"""Cache shared parent outputs so all local fusion rules see identical images."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
NET=HERE.parent/"temporal-network"
sys.path.insert(0,str(NET))
from inputs import previous,sequence,build
spec=importlib.util.spec_from_file_location("local_gate_parents",NET/"evaluate.py")
ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
sys.path.insert(0,str(HERE.parent/"variance-bm3d"))
from operator_bm3d import apply

def assignments(stage):
    src=HERE.parent/"appearance-transfer"
    if stage=="dev":
        rows=[dict(domain="opened-textures",source=v["source"],key=v["key"],path=src/"images"/(v["key"]+".npz"),
            root=HERE.parent/"restoration-confirm",motion=v["motion"]) for v in json.loads((src/"design.json").read_text())["assignments"]
            if v["split"]=="test"]
        native=HERE.parent/"restoration-confirm"
        for clip in json.loads((native/"design.json").read_text())["clips"][:15]:
            key=clip["clip_id"]
            for start in json.loads((native/"images"/key/"complete.json").read_text())["windows"]:
                rows.append(dict(domain="native",source=key,key=key+"_"+str(start),path=native/"images"/key/(str(start)+".npz"),
                    root=native,motion=key))
    else:
        rows=[dict(domain="objects",source=v["source"],key=v["key"],path=HERE/"images"/(v["key"]+".npz"),
            root=HERE.parent/"fast-confirm",motion=v["motion"]) for v in json.loads((HERE/"design.json").read_text())["assignments"]]
        for tag in sorted(p.parent.name for p in (HERE.parents[2]/"cache/grandtour-exposure").glob("*/hdr_frames.tar")):
            for start in (130,240,460,570):
                key=tag+"_"+str(start);rows.append(dict(domain="robot",source=tag,key=key,path=HERE/"robot-inputs"/(key+".npz")))
    return rows

def lane(job):
    rows,core=job;os.sched_setaffinity(0,{core,core+1});cv2.setNumThreads(1);torch.set_num_threads(2)
    ev.HERE=NET;old=ev.weights(841135,("motion","video"))
    ev.HERE=HERE.parent/"appearance-transfer";mixed=ev.weights(841135,("motion","video"))
    bm=json.loads((HERE.parent/"variance-bm3d/selection.json").read_text())
    for row in rows:
        target=HERE/"parents"/row["domain"]/(row["key"]+".npz")
        if target.exists():
            continue
        while not row["path"].is_file():
            time.sleep(.5)
        if "root" in row:
            with np.load(row["root"]/"motion"/(row["motion"]+".npz")) as z:
                clock,arr,gyro=previous.reference.sensors(z)
        outputs={}
        with np.load(row["path"]) as z:
            centers=z["centers"][-12:]
            for l,ms in ((50,20),(200,12),(1000,8)):
                raw=z[f"raw_{l}_{ms}"][-12:]
                if row["domain"]=="robot":
                    photo=np.stack([previous.optics.filter_rgb_exact(q,l,ms) for q in raw])
                    temporal=build(photo,l*ms/8)
                    obs=np.concatenate((raw,photo,np.stack(temporal["four"]),z[f"field_{l}"]),axis=3)
                else:
                    obs=sequence(raw,clock,arr,gyro,centers,l,ms)
                    temporal=build(obs[:,:,:,3:6],l*ms/8)
                outputs[f"classic_{l}"]=np.stack([previous.restore_color(q) for q in temporal["four_detail"]])
                mode="video" if l==50 else "motion"
                outputs[f"mixed_{l}"]=ev.output({mode:mixed[mode]},obs,l,ms)[mode]
                if row["domain"] in ("objects","robot"):
                    outputs[f"old_{l}"]=ev.output({mode:old[mode]},obs,l,ms)[mode]
                    amount=float(bm[str(l)]["by_shutter"][str(ms)].split("/")[1])
                    framewise=apply(raw,l,ms,amount)
                    outputs[f"bm_{l}"]=framewise
                    outputs[f"bm4_{l}"]=np.stack(build(framewise,l*ms/8)["four"])
        target.parent.mkdir(exist_ok=True,parents=True)
        tmp=target.with_suffix(".tmp.npz");np.savez(tmp,**outputs);tmp.replace(target)
        print(row["domain"],row["key"],flush=True)

if __name__=="__main__":
    stage=sys.argv[1];rows=assignments(stage)
    cores=(0,4,8) if stage=="dev" else (2,6,10)
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(rows[i::len(cores)],c) for i,c in enumerate(cores)]))

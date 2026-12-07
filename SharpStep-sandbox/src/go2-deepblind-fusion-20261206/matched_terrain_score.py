"""Score matched, blind-to-validation-terrain weight sets on the same strong frames from each world."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
import torch
from matched_terrain import ROOT,TERRAINS
from study_data import HERE,ARMS,write_rows,save_json
from screen import configure,SEEDS
from selection import digest
from campaign_models import folder,network
from optical_stream import OpticalStream
from ground_optical_inputs import load_guides
from ground_optics import GroundOptics
from convergence_validation import compare,PAIRS
from data import read

SEED=SEEDS[0];RECIPES=("cal__usr","long__usr","ambiguity__usr","three__precondition","ground")
def weights(n,t):
    return (HERE/"ground-optics/fits"/f"ground-{t}-{SEED}" if n=="ground" else folder(n,t,SEED))
def ready():
    return all((weights(n,t)/"done.json").is_file() for n in RECIPES for t in ARMS)
def freeze():
    if not ready():raise ValueError("Unfinished preselected fit")
    sources=("matched_terrain.py","matched_terrain_score.py","matched-terrain/protocol.txt","matched-terrain/design.json","matched-terrain/routes.json",
             "campaign_models.py","optical_fusion.py","optical_stream.py","development_inputs.py","ground-plane/train/data.npz","terrain_surface.py","ground_optical_inputs.py","ground_optics.py","ground_optical_study.py","ground_plane.py","ground-optics/protocol.txt","ground-plane/regularization.json")
    doc=dict(recipes=RECIPES,seed=SEED,sources={name:digest(HERE/name) for name in sources},
             weights={str((weights(n,t)/"best.pt").relative_to(HERE)):digest(weights(n,t)/"best.pt") for n in RECIPES for t in ARMS},
             plane_models={t:digest(HERE/"ground-plane"/(t+".joblib")) for t in ARMS})
    doc["recipes"]=list(doc["recipes"])
    if (ROOT/"freeze.json").is_file() and read(ROOT/"freeze.json")!=doc:raise ValueError("Frozen systems changed")
    save_json(ROOT/"freeze.json",doc)

@torch.inference_mode()
def score():
    freeze()
    configure();s=OpticalStream(ROOT.name)
    for r in s.routes:
        key=r.r["key"]
        with np.load(ROOT/"coldstart"/(key+".npz")) as e,np.load(ROOT/"dataset"/key/"features.npz") as f:r.s=np.concatenate((e["s"],f["s"]))
    planes=load_guides(s)
    with (HERE/"groups"/(ROOT.name+".csv")).open() as f:
        keys={(r["route"],int(r["frame"])) for r in csv.DictReader(f) if int(r["strong"])}
    ids=[(i,j) for i,j in s.keys if (s.routes[i].r["key"],j) in keys]
    if len(ids)!=len(keys):raise ValueError("Wrong strong population")
    for n in RECIPES:
        for t in ARMS:
            dest=ROOT/"frames"/f"{n}-{t}.csv"
            if dest.is_file():continue
            if n=="ground":
                net=GroundOptics().cuda().eval();net.load_state_dict(torch.load(weights(n,t)/"best.pt",weights_only=True,map_location="cpu"))
            else:net=network(n,t,SEED)
            rows=[]
            for pos in range(0,len(ids),2):
                block=ids[pos:pos+2];args,ref=s.numbered_batch(block,t,"native",True)
                if n=="ground":args=(*args,torch.as_tensor(np.stack([planes[i][t][j] for i,j in block]),device="cuda"))
                out=net(*args).clamp(0,1).mul(255).round()
                mse=(out-ref.mul(255).round()).square().mean((1,2,3))
                for (i,j),m in zip(block,mse.tolist()):
                    r=s.routes[i].r;rows.append(dict(family=r["family"],route=r["key"],terrain=r["terrain"],frame=j,mse=m))
            if len(rows)!=len(keys):raise ValueError(dest)
            write_rows(dest,rows);del net;print(n,t,len(rows),flush=True)
    results=[];by={}
    for n in RECIPES:
        for t in ARMS:
            with (ROOT/"frames"/f"{n}-{t}.csv").open() as f:raw=list(csv.DictReader(f))
            for terrain in (*TERRAINS,"all"):
                by[n,t,terrain]={(r["family"],r["route"],r["frame"]):float(r["mse"]) for r in raw if terrain=="all" or r["terrain"]==terrain}
    for terrain in (*TERRAINS,"all"):
        for n in RECIPES:
            for a,b in PAIRS:results.append(dict(terrain=terrain,reference=n,model=n,base=a,arm=b,**compare(by[n,a,terrain],by[n,b,terrain])))
            if n!="cal__usr":results.append(dict(terrain=terrain,reference="cal__usr",model=n,base="full",arm="full",**compare(by["cal__usr","full",terrain],by[n,"full",terrain])))
    write_rows(ROOT/"gains.csv",results)
if __name__=="__main__":score()

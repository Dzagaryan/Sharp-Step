"""Measure whether a matched change of surface appearance changes the value of robot inputs."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from study_data import HERE,ARMS,write_rows,save_json
from screen import configure,SEEDS,archive_state
from data import read
from extended_data import GeometryInputs
from appearance_data import ROOT,VARIANTS,AppearanceInputs
from optical_fusion import OpticalFusion
from optical_screen import trial2

def train(seed):
    tr=AppearanceInputs("train",seed);va=GeometryInputs("validation");init=archive_state()
    for arm in ARMS:trial2("usr",arm,seed,tr,va,init,role=ROOT)

@torch.inference_mode()
def score(regime,seed):
    val=GeometryInputs("validation");rows=[]
    for arm in ARMS:
        net=OpticalFusion("usr").cuda().eval()
        path=HERE/regime/"fits"/f"usr-{arm}-{seed}"/"best.pt"
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        for i,route in enumerate(val.routes):
            loc=ROOT/"validation"/route.r["key"]
            index=read(loc/"ready.json")["frames"]
            for variant in VARIANTS:
                data=[np.load(loc/(variant+"."+p+".npy"),mmap_mode="r") for p in ("x","y")]
                for start in range(0,len(index),4):
                    ids=index[start:start+4];chunk=data[0][start:start+4]
                    a,_=val.batch([(i,route.r["ids"].index(k),0,0) for k in ids],arm)
                    tens=lambda z:torch.as_tensor(z.copy(),device="cuda").permute(0,3,1,2).float()
                    out=net(tens(chunk)/255,*a[1:]);mse=(out.clamp(0,1).mul(255).round()-tens(data[1][start:start+4])).square().mean((1,2,3))
                    for k,v in zip(ids,mse.tolist()):rows.append(dict(family=route.r["family"],route=route.r["key"],frame=k,variant=variant,arm=arm,mse=v))
    write_rows(ROOT/f"frames-{regime}-{seed}.csv",rows)
    agg=defaultdict(list)
    for r in rows:agg[r["variant"],r["arm"],r["family"]].append(r["mse"])
    families=sorted({r["family"] for r in rows})
    boot=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)));out=[]
    for variant in VARIANTS:
        for older,newer in (("rgb","path"),("path","path_commands"),("path_commands","full"),("path_sensors","full"),("rgb","full")):
            x,y=[np.array([np.mean(agg[variant,a,f]) for f in families]) for a in (newer,older)]
            lo,hi=np.quantile(100*(1-x[boot].mean(1)/y[boot].mean(1)),[.025,.975])
            out.append(dict(training=regime,arch="usr",seed=seed,variant=variant,arm=newer,base=older,
                       mse_base=y.mean(),mse_new=x.mean(),gain=100*(1-x.mean()/y.mean()),low=lo,high=hi,frames=len(val.hard),families=len(families)))
    write_rows(ROOT/f"gains-{regime}-{seed}.csv",out)
    print(regime,seed,len(rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("train","score"));p.add_argument("--training",choices=("calibration","appearance"),default="calibration")
    p.add_argument("--seed",type=int,default=SEEDS[0]);args=p.parse_args();configure()
    if args.action=="train":train(args.seed)
    else:score(args.training,args.seed)

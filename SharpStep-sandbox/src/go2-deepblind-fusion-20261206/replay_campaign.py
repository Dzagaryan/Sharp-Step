"""Verify direct robot replay of general training and tiling recipes before confirmation."""
import argparse
import numpy as np
import torch
from study_data import HERE,ARMS,save_json
from screen import SEEDS
from campaign_models import ROOT,network,predict,source
from restore import RobotRestorer
from optical_stream import OpticalStream
from data import read

@torch.inference_mode()
def run(locked,recipes=None):
    if locked:
        lock=read(ROOT/"freeze.json");cohort="prospective-3"
        names=[(lock["selected"]["full"],t) for t in ARMS]+[(lock["baseline_rgb"],"rgb"),(lock["selected"]["full"],"full_command_path")]
    else:
        cohort="maneuvers";names=[(n,t) for n in (recipes or ("cal__usr","tile__phase__phase","one__spectrum")) for t in ARMS]
    stream=OpticalStream(cohort,"development" if not locked else None)
    tests=[]
    for n,t in names:
        arm="full" if t=="full_command_path" else t;flag=arm!=t
        model=RobotRestorer(n,arm,SEEDS[0],flag);net=model.net
        for i,j in [(0,0),(0,7),(1,8),(3,81),(7,149)]:
            route=stream.routes[i]
            from pathlib import Path
            path=Path(route.r["motion"]);rec=model.open(path,path.parents[1]/"wire.json")
            actual=model(route.x[j],rec,(j+.5)/30)
            a,_=stream.numbered_batch([(i,j)],arm,"commands_in_predictor" if flag else "native",source(n))
            out=predict(n,net,a)[0].mul(255).clamp(0,255).round().byte().permute(1,2,0).cpu().numpy()
            diff=np.abs(actual.astype("i2")-out.astype("i2"))
            if diff.max()>1:raise ValueError((n,t,i,j,diff.max()))
            tests.append(dict(arch=n,arm=t,route=route.r["key"],frame=j,maximum_rgb8=int(diff.max()),different_pixels=int(np.count_nonzero(diff))))
        print(n,t,flush=True)
    dest="campaign-locked-replay.json" if locked else "campaign-development-replay.json"
    if recipes:dest="campaign-replay-"+"-".join(recipes)+".json"
    save_json(HERE/"diagnostics"/dest,dict(tests=tests))
if __name__=="__main__":
    p=argparse.ArgumentParser();options=p.add_mutually_exclusive_group()
    options.add_argument("--locked",action="store_true");options.add_argument("--recipes",nargs="+")
    args=p.parse_args();run(args.locked,args.recipes)

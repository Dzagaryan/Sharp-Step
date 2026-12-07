"""Evaluate source specificity when the same sharp pose is exposed under two actual Go2 motions."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import numpy as np
import torch
from study_data import HERE,ARMS,write_rows,save_json
from crossed_exposures import build
from development_inputs import DevelopmentInputs,roles
from optical_fusion import OpticalFusion
from screen import configure,SEEDS
from data import read

ROOT=HERE/"matched-motion-validation"
WEIGHTS=("calibration","crossed-exposures")
SEED=SEEDS[0]

def generate():
    available=[r for r in read(HERE/"maneuvers/routes.json") if r["family"] in roles()["development_validation"]]
    fam=sorted({r["family"] for r in available})
    routes={r["key"]:r for r in available}
    route_names={f:sorted(r["key"] for r in available if r["family"]==f) for f in fam}
    pairs=[]
    for i,f in enumerate(fam):
        other=fam[(i+3)%len(fam)]
        for branch,key in enumerate(route_names[f]):
            pairs.append(dict(motion=key,scene=route_names[other][1-branch],shift=(19*i+37*branch+23)%150))
    if {r["motion"] for r in pairs}!={r["scene"] for r in pairs} or len(pairs)!=12:raise ValueError("Validation permutation")
    save_json(ROOT/"design.json",dict(families=fam,routes=pairs))
    with ProcessPoolExecutor(4) as exe:
        list(exe.map(partial(build,output_root=ROOT/"images"),[(p,routes[p["motion"]],routes[p["scene"]]) for p in pairs]))
    checks=[read(ROOT/"images"/p["motion"]/"ready.json") for p in pairs]
    save_json(ROOT/"population.json",dict(routes=len(pairs),families=len(fam),frames=150*len(pairs),
                                            native_fallback=sum(len(r["native_fallback"]) for r in checks)))

@torch.inference_mode()
def evaluate():
    data=DevelopmentInputs("development_validation")
    by={r.r["key"]:i for i,r in enumerate(data.routes)}
    pairs=read(ROOT/"design.json")["routes"];cases=[];sources={}
    hard=set(data.new_hard)
    for rec in pairs:
        i,n=by[rec["motion"]],by[rec["scene"]];d=ROOT/"images"/rec["motion"]
        invalid=set(read(d/"ready.json")["native_fallback"])
        sources[i]=[np.load(d/(tag+".npy"),mmap_mode="r") for tag in ("x","y")]
        for j in range(150):
            if (i,j) in hard:cases.append((i,j,n,(j+rec["shift"])%150,j in invalid))
    for regime in WEIGHTS:
        out=[]
        for arm in ARMS:
            dest=HERE/regime/"fits"/f"usr-{arm}-{SEED}"
            net=OpticalFusion("usr").cuda().eval()
            net.load_state_dict(torch.load(dest/"best.pt",weights_only=True,map_location="cpu"))
            for k in range(0,len(cases),6):
                batch=cases[k:k+6]
                if any(v[-1] for v in batch):raise ValueError("Registered comparison needs a valid second motion for every targeted frame")
                a,_=data.batch([(i,j,0,0) for i,j,n,h,_ in batch],arm)
                from_array=lambda images:torch.as_tensor(np.stack(images),device="cuda").permute(0,3,1,2).float()
                x=from_array([sources[i][0][j] for i,j,n,h,_ in batch])/255
                ref=from_array([sources[i][1][j] for i,j,n,h,_ in batch])
                _,xy,p,s,c=a
                alternatives={"native":(p,s,c)}
                if arm=="full":
                    foreign,_=data.batch([(n,h,0,0) for i,j,n,h,_ in batch],"full")
                    pf,sf,cf=foreign[2:]
                    alternatives.update(path_from_same_scene=(pf,s,c),commands_from_same_scene=(p,s,cf),
                                        sensors_from_same_scene=(p,sf,c),all_from_same_scene=(pf,sf,cf))
                base=net.base(x)
                for mode,(pp,ss,cc) in alternatives.items():
                    pred=net(x,xy,pp,ss,cc,base_rgb=base)
                    if k==0:torch.testing.assert_close(pred,net(x,xy,pp,ss,cc),atol=0,rtol=0)
                    ms=(pred.mul(255).clamp(0,255).round()-ref).square().mean((1,2,3),dtype=torch.float64)
                    for (i,j,n,h,_),e in zip(batch,ms.tolist()):
                        r=data.routes[i].r;center=data.routes[n].r
                        out.append(dict(training=regime,arm=arm,condition=mode,family=r["family"],route=r["key"],frame=j,
                                        center_family=center["family"],center_route=center["key"],center_frame=h,mse=e))
            del net
        write_rows(ROOT/f"{regime}-frames.csv",out)
    from paired_motion_stats import reaggregate
    reaggregate()
if __name__=="__main__":
    configure();generate();evaluate()

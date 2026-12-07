"""Separate scene-dependent restoration errors from sensitivity to repeat camera noise on validation."""
from collections import defaultdict
import csv
import numpy as np
import torch
from study_data import HERE, ARMS, save_json, write_rows
from screen import configure, SEEDS
from extended_data import GeometryInputs
from optical_fusion import OpticalFusion
from data import noisy,read
import clearance

REPEATS=8
@torch.inference_mode()
def run():
    configure();val=GeometryInputs("validation");nets={}
    for arm in ARMS:
        net=OpticalFusion("usr").cuda().eval()
        path=HERE/"round2/fits"/f"usr-{arm}-{SEEDS[0]}"/"best.pt"
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));nets[arm]=net
    rows=[]
    for i,route in enumerate(val.routes):
        hard=[j for ri,j in val.hard if ri==i]
        if not hard:continue
        pose,centers,p,rot,view=clearance.setup(route.r)
        for k in read(clearance.ROOT/"plan.json")[route.r["family"]]:
            box=view.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        for j in hard:
            k=route.r["ids"][j]
            ts,_=clearance.imaging.render.quadrature(centers[k:k+1],20,48)
            clean=clearance.imaging.kernel(view,*pose(ts[0]))
            scene=route.r["scene"]
            frames=[noisy(clean,scene+104729*n,k) for n in range(REPEATS)]
            np.testing.assert_array_equal(frames[0],route.x[j])
            raw=torch.as_tensor(np.stack(frames),device="cuda").permute(0,3,1,2).float()/255
            for arm in ("observed",*ARMS):
                ref=torch.as_tensor(route.y[j].copy(),device="cuda").permute(2,0,1).double()
                if arm=="observed":outputs=raw.mul(255).round()
                else:
                    a,_=val.batch([(i,j,0,0)],arm)
                    estimates=[]
                    for x in raw.split(2):
                        v=[q.expand(len(x),*q.shape[1:]) for q in a[1:]]
                        estimates.append(nets[arm](x,*v).mul(255).clamp(0,255).round())
                    outputs=torch.cat(estimates)
                y=outputs.double()
                variance=y.var(dim=0,unbiased=True).mean().item()
                bias=((y.mean(0)-ref).square().mean().item()-variance/REPEATS)
                error=(y-ref).square().mean().item()
                if abs(error-bias-variance)>1e-8:raise ArithmeticError("Variance decomposition")
                rows.append(dict(family=route.r["family"],route=route.r["key"],frame=k,arm=arm,
                                mse=error,persistent=bias,noise_variance=variance))
        print(route.r["key"],len(hard),flush=True)
    write_rows(HERE/"diagnostics/repeated-exposure-frames.csv",rows)
    groups=defaultdict(list)
    for r in rows:groups[r["arm"],r["family"]].append([r["mse"],r["persistent"],r["noise_variance"]])
    summary={}
    for arm in ("observed",*ARMS):
        per_fam=np.array([np.mean(v,0) for (a,fam),v in groups.items() if a==arm])
        scores=per_fam.mean(0)
        summary[arm]=dict(mse=scores[0],persistent=scores[1],noise_variance=scores[2],variance_share_percent=100*scores[2]/scores[0])
    save_json(HERE/"diagnostics/repeated-exposure.json",dict(arch="usr",seed=SEEDS[0],repeats=REPEATS,frames=len(val.hard),
              families=len({r["family"] for r in rows}),inputs=summary,
              scope="Conditional noise variance and bias of these predictors. Eight actual photon and read-noise draws per pose and scene, including the original raw image. Each scene is weighted equally by route family."))
if __name__=="__main__":run()

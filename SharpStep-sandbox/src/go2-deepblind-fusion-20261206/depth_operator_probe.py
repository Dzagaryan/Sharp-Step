"""Can floor geometry or even privileged scene depth improve a correctly directed blur inverse?"""
from collections import defaultdict
import csv
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from study_data import HERE, Inputs, FLAGS, predictor, write_rows, save_json
from screen import configure, SEEDS
from selection import digest
from confirm import load_net
from data import read
from geometry import A
from exposure_operator import ExposureOperator,deconvolve
from floor_rgb import geometry
import clearance

def inverse_grid(q,r,mode,plane,scene,center_pos,center_rotation,rays):
    world_rays=rays@r.T
    if mode=="scene_oracle":
        scene.paint(center_pos+center_rotation@q,center_rotation@r)
        inverse_z=1/np.maximum(scene.depth,.05)
    else:
        far=1.5 if mode=="plane_1p5m" else 4.
        inverse_z=world_rays[:,:,0]/(far-q[0])
        if plane is not None:
            ground=(world_rays@plane)/max(1-plane@q,.1)
            inverse_z=np.maximum(inverse_z,ground)
    reference=(world_rays+q[None,None]*inverse_z[:,:,None])@A.T
    pixels=reference[:,:,:2]/np.maximum(reference[:,:,2:],.01)
    return pixels.transpose(2,0,1).reshape(2,-1).astype("f4")

@torch.inference_mode()
def run():
    configure();val=Inputs("validation");lock=read(HERE/"freeze.json");base=lock["baseline_rgb"]
    net=load_net(base,"rgb",SEEDS[0],lock);records=[]
    info={(r["arm"],r["route"],int(r["frame"])):np.array([float(r[k]) for k in ("plane_x","plane_y","plane_z")])
          for r in csv.DictReader((HERE/"diagnostics/floor-validation.csv").open())}
    yy,xx=np.mgrid[:216,:384];rays=np.stack([xx,yy,np.ones_like(xx)],-1)@np.linalg.inv(A).T
    for i,route in enumerate(val.routes):
        r=route.r;_,ctr,pos,rotation,view=clearance.setup(r);view.call=clearance.imaging.fast_sharp()
        for k in read(clearance.ROOT/"plan.json")[r["family"]]:
            box=view.boxes[k];box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
        plane_true=geometry(route)
        preds=predictor("feature",-1)(route.s,route.c,route.g,FLAGS["off"])
        for j in np.flatnonzero(route.strength>=4.37):
            frame=r["ids"][j]
            a,sharp=val.batch([(i,j,0,0)],"rgb");x=a[0];prior=net(*a).clamp(0,1)
            mid=np.empty((9,6))
            mid[::2]=preds[j];mid[1::2]=(preds[j,:-1]+preds[j,1:])*.5
            rr=Rotation.from_rotvec(mid[:,3:]).as_matrix()
            for mode in ("plane_1p5m","plane_4m","rgb","path","path_commands","path_sensors","full","true_floor","scene_oracle"):
                normal=info.get((mode,r["key"],frame)) if mode!="true_floor" else plane_true[j]
                grids=[inverse_grid(p[:3],rm,mode,normal,view,pos[frame],rotation[frame],rays) for p,rm in zip(mid,rr)]
                g=torch.as_tensor(np.stack(grids)[None],device=x.device)
                op=ExposureOperator.from_grid(g,*x.shape[-2:])
                y=deconvolve(op,x,prior,2.).clamp(0,1).mul(255).round()
                records.append(dict(route=r["key"],family=r["family"],frame=frame,depth_source=mode,
                                    restored_mse=(y-sharp.mul(255).round()).square().mean().item(),
                                    forward_mse=((op.apply(sharp)-x)*255).square().mean().item()))
    write_rows(HERE/"diagnostics/depth-operator-frames.csv",records)
    results={}
    for metric in ("restored_mse","forward_mse"):
        g=defaultdict(lambda:defaultdict(list))
        for r in records:g[r["depth_source"]][r["family"]].append(r[metric])
        results[metric]={k:float(np.mean([np.mean(v) for v in group.values()])) for k,group in g.items()}
    save_json(HERE/"diagnostics/depth-operator.json",dict(validation=87,base=base,regularizer=2.,means=results))
    print(results)
if __name__=="__main__":run()

"""Measure at inference how training-sized crops change central restored pixels and signal effects."""
from collections import defaultdict
import numpy as np
import torch
from study_data import HERE,Inputs,ARMS,write_rows,save_json
from screen import configure, SEEDS
from fusion import Fusion
from optical_fusion import OpticalFusion
from extended_data import GeometryInputs

@torch.inference_mode()
def run():
    configure();out=[]
    for arch,klass,loader,root in (("spectrum",Fusion,Inputs,HERE),("usr",OpticalFusion,GeometryInputs,HERE/"round2")):
        val=loader("validation")
        for arm in ARMS:
            path=root/"fits"/f"{arch}-{arm}-{SEEDS[0]}"/"best.pt"
            net=klass(arch).cuda().eval()
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            for i,j in val.hard:
                refargs,sharp=val.batch([(i,j,0,0)],arm)
                full=net(*refargs).clamp(0,1).mul(255).round()
                sharp=sharp.mul(255).round()
                r=val.routes[i].r
                # Multiples of 16 preserve the pooling origin in all three windows.
                # A central 32×32 tile has an exactly matched target for 96/160/full windows.
                for cx,cy in ((80,80),(192,112),(304,128)):
                    target=sharp[:,:,cy-16:cy+16,cx-16:cx+16]
                    base=full[:,:,cy-16:cy+16,cx-16:cx+16]
                    for side in (96,160,0):
                        if side:
                            x=cx-side//2;y=cy-side//2
                            args,_=val.batch([(i,j,x,y)],arm,side)
                            rendered=net(*args).clamp(0,1).mul(255).round()
                            z=side//2;estimate=rendered[:,:,z-16:z+16,z-16:z+16]
                        else:estimate=base
                        out.append(dict(arch=arch,arm=arm,route=r["key"],family=r["family"],frame=r["ids"][j],
                                        cx=cx,cy=cy,side=side,mse=(estimate-target).square().mean().item(),
                                        deviation_from_full=(estimate-base).square().mean().item()))
    write_rows(HERE/"diagnostics/crop-context-frames.csv",out)
    g=defaultdict(lambda:defaultdict(list))
    for r in out:
        g[r["arch"],r["arm"],r["side"]][r["family"]].append([r["mse"],r["deviation_from_full"]])
    summary=[]
    for (a,arm,side),fam in g.items():
        mse,delta=np.mean([np.mean(values,axis=0) for values in fam.values()],axis=0)
        summary.append(dict(arch=a,arm=arm,side=side,mse=mse,deviation_from_full=delta))
    write_rows(HERE/"diagnostics/crop-context.csv",summary)
    print(summary)
if __name__=="__main__":run()

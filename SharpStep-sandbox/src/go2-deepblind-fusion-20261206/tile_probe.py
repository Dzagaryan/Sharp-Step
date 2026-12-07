"""Use training-sized context while restoring every pixel; compare with full-frame inference."""
from collections import defaultdict
import numpy as np
import torch
from study_data import HERE,Inputs,ARMS,write_rows,save_json
from screen import configure, SEEDS
from selection import digest
from fusion import Fusion
from optical_fusion import OpticalFusion
from extended_data import GeometryInputs

def windows(n,side=96,step=48):
    if n<side:raise ValueError((n,side))
    starts=list(range(0,n-side+1,step))
    if starts[-1]!=n-side:starts.append(n-side)
    bounds=[0]+[(a+b+side)//2 for a,b in zip(starts[:-1],starts[1:])]+[n]
    return list(zip(starts,bounds,bounds[1:]))

def tiled(net,args,side=96,step=48):
    x,xy,p,s,c=args
    b,k,h,w=x.shape
    info=[(u,v,left,right,top,bottom) for v,top,bottom in windows(h,side,step) for u,left,right in windows(w,side,step)]
    output=x.new_empty(b,3,h,w)
    for begin in range(0,len(info),8):
        entries=info[begin:begin+8]
        images=torch.cat([x[:,:,v:v+side,u:u+side] for u,v,*_ in entries])
        origins=torch.cat([xy+xy.new_tensor([u,v]) for u,v,*_ in entries])
        r=len(entries)
        def repeat(value):return value.repeat((r,)+(1,)*(value.ndim-1))
        predictions=net(images,origins,repeat(p),repeat(s),repeat(c))
        for t,(u,v,left,right,top,bottom) in enumerate(entries):
            output[:,:,top:bottom,left:right]=predictions[t*b:(t+1)*b,:,top-v:bottom-v,left-u:right-u]
    return output

@torch.inference_mode()
def run():
    configure();out=[]
    for arch,klass,loader,root in (("spectrum",Fusion,Inputs,HERE),("cmx",Fusion,Inputs,HERE),("usr",OpticalFusion,GeometryInputs,HERE/"round2")):
        val=loader("validation")
        for arm in (("rgb",) if arch=="cmx" else ARMS):
            folder=root/"fits"/f"{arch}-{arm}-{SEEDS[0]}"
            net=klass(arch).cuda().eval()
            net.load_state_dict(torch.load(folder/"best.pt",weights_only=True,map_location="cpu"))
            for k,(i,j) in enumerate(val.hard):
                a,sharp=val.batch([(i,j,0,0)],arm)
                if k==0:torch.testing.assert_close(tiled(lambda x,*rest:x,a),a[0],rtol=0,atol=0)
                for name,pred in (("full",net(*a)),("tiled",tiled(net,a))):
                    z=pred.clamp(0,1).mul(255).round()
                    mse=(z-sharp.mul(255).round()).square().mean().item()
                    r=val.routes[i].r
                    out.append(dict(arch=arch,arm=arm,view=name,route=r["key"],family=r["family"],frame=r["ids"][j],mse=mse))
            print(arch,arm,flush=True)
    write_rows(HERE/"diagnostics/tiled-rgb-frames.csv",out)
    gg=defaultdict(lambda:defaultdict(list))
    for r in out:gg[r["arch"],r["arm"],r["view"]][r["family"]].append(r["mse"])
    result=[dict(arch=a,arm=t,view=m,mse=float(np.mean([np.mean(v) for v in group.values()]))) for (a,t,m),group in gg.items()]
    write_rows(HERE/"diagnostics/tiled-rgb.csv",result)
if __name__=="__main__":run()

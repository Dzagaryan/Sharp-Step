"""Balance all eight direct input combinations in training to test redundancy at fixed weights."""
from collections import defaultdict
import hashlib
from itertools import product
import numpy as np
import torch
from study_data import HERE,IDENTITY,write_rows,save_json
from screen import configure, SEEDS, archive_state
from optical_fusion import OpticalFusion
from optical_screen import trial2
from extended_data import GeometryInputs

ROOT=HERE/"factorial"
class BalancedInputs(GeometryInputs):
    def batch(self,picks,arm,side=None,device="cuda",dropout=None):
        if dropout is not None:
            code=np.asarray(picks,dtype="<u4").tobytes()+SEEDS[0].to_bytes(4,"little")
            draw=int.from_bytes(hashlib.blake2b(code,digest_size=8).digest(),"little")
            dropout=np.random.default_rng(draw).random((len(picks),3))>=.5
        return super().batch(picks,arm,side,device,dropout)
@torch.inference_mode()
def evaluate(va):
    result=[];seed=SEEDS[0]
    for scheme in ("round2","factorial"):
        net=OpticalFusion("usr").cuda().eval()
        path=HERE/scheme/"fits"/f"usr-full-{seed}"/"best.pt"
        net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        for start in range(0,len(va.hard),4):
            chunk=va.hard[start:start+4];a,y=va.batch([(i,j,0,0) for i,j in chunk],"full")
            x,xy,p,s,c=a
            base=net.base(x)
            identity=torch.as_tensor(IDENTITY,device=x.device).expand_as(p)
            for path_on,cmd_on,sensor_on in product((False,True),repeat=3):
                pred=net(x,xy,p if path_on else identity,s if sensor_on else torch.zeros_like(s),
                         c if cmd_on else torch.zeros_like(c),base_rgb=base)
                mse=(pred.clamp(0,1).mul(255).round()-y.mul(255).round()).square().mean((1,2,3))
                for (i,j),v in zip(chunk,mse.tolist()):
                    r=va.routes[i].r
                    result.append(dict(training=scheme,path=int(path_on),commands=int(cmd_on),sensors=int(sensor_on),
                                       family=r["family"],route=r["key"],frame=r["ids"][j],mse=v))
    write_rows(ROOT/"validation-frames.csv",result)
    grouped=defaultdict(lambda:defaultdict(list))
    for r in result:grouped[r["training"],r["path"],r["commands"],r["sensors"]][r["family"]].append(r["mse"])
    ordered=sorted({r["family"] for r in result}); means={key:np.array([np.mean(fam[f]) for f in ordered]) for key,fam in grouped.items()}
    draw=np.random.default_rng(126206).integers(len(ordered),size=(20000,len(ordered)))
    table=[]
    for (scheme,p,c,s),v in means.items():
        for what,old in (("path",(0,c,s)),("commands",(p,0,s)),("sensors",(p,c,0))):
            if old==(p,c,s):continue
            base=means[scheme,*old]
            ci=np.quantile(100*(1-v[draw].mean(1)/base[draw].mean(1)),[.025,.975])
            table.append(dict(training=scheme,path=p,commands=c,sensors=s,added=what,mse_ref=base.mean(),mse_new=v.mean(),
                              gain=100*(1-v.mean()/base.mean()),low=ci[0],high=ci[1]))
    write_rows(ROOT/"validation-gains.csv",table)
def main():
    configure();va=GeometryInputs("validation");tr=BalancedInputs("train")
    trial2("usr","full",SEEDS[0],tr,va,archive_state(),role="factorial")
    evaluate(va)
if __name__=="__main__":main()

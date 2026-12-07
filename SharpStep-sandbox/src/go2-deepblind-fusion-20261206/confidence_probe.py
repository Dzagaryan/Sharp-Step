"""Intervene on frame-specific source weights only, preserving every observed input and model weight."""
from collections import defaultdict
import numpy as np
import torch
from study_data import HERE,write_rows,save_json
from screen import configure, SEEDS
from extended_data import GeometryInputs
from optical_fusion import OpticalFusion

@torch.inference_mode()
def run():
    configure();tr=GeometryInputs("train");va=GeometryInputs("validation")
    net=OpticalFusion("embrace").cuda().eval()
    p=HERE/"round2/fits"/f"embrace-full-{SEEDS[0]}"/"best.pt"
    net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
    def measured(bank,keys):
        logits=[]
        def record(_,unused,value):logits.append(value.detach().cpu())
        hook=net.reliability.register_forward_hook(record)
        try:
            for start in range(0,len(keys),4):
                a,_=bank.batch([(i,j,0,0) for i,j in keys[start:start+4]],"full")
                net(*a)
        finally:hook.remove()
        return torch.cat(logits)
    train_logits=measured(tr,tr.hard[::5]);logits=measured(va,va.hard)
    assert len(logits)==len(va.hard)
    mean=train_logits.mean(0)
    fam=[va.routes[i].r["family"] for i,j in va.hard]
    strength=np.array([va.routes[i].strength[j] for i,j in va.hard])
    donors=[int(np.argmin(np.where(np.asarray(fam)!=f,np.abs(strength-strength[t]),np.inf))) for t,f in enumerate(fam)]
    result=[]
    for mode in ("native","training_mean_logits","other_family_logits","equal_weight"):
        for start in range(0,len(va.hard),4):
            chunk=va.hard[start:start+4];size=len(chunk)
            a,sharp=va.batch([(i,j,0,0) for i,j in chunk],"full")
            replace=None
            if mode=="training_mean_logits":replace=mean[None].expand(size,-1)
            if mode=="other_family_logits":replace=logits[donors[start:start+size]]
            if mode=="equal_weight":replace=torch.zeros_like(logits[start:start+size])
            hook=net.reliability.register_forward_hook(lambda m,incoming,v:replace.to(v)) if replace is not None else None
            try:y=net(*a).clamp(0,1).mul(255).round()
            finally:
                if hook is not None:hook.remove()
            mse=(y-sharp.mul(255).round()).square().mean((1,2,3))
            for (i,j),v in zip(chunk,mse.tolist()):
                r=va.routes[i].r
                result.append(dict(route=r["key"],family=r["family"],frame=r["ids"][j],condition=mode,mse=v))
    write_rows(HERE/"diagnostics/source-weights-frames.csv",result)
    g=defaultdict(lambda:defaultdict(list))
    for r in result:g[r["condition"]][r["family"]].append(r["mse"])
    ordered=sorted(set(fam));ms={k:np.array([np.mean(gr[f]) for f in ordered]) for k,gr in g.items()}
    draw=np.random.default_rng(126206).integers(len(ordered),size=(20000,len(ordered)))
    summary={}
    for mode,x in ms.items():
        reference=ms["native"];boot=100*(1-x[draw].mean(1)/reference[draw].mean(1))
        summary[mode]=dict(mse=x.mean(),gain=100*(1-x.mean()/reference.mean()),low=np.quantile(boot,.025),high=np.quantile(boot,.975))
    probabilities=logits.reshape(len(logits),3,-1).softmax(1)
    save_json(HERE/"diagnostics/source-weights.json",dict(arch="embrace",arm="full",phase="validation",results=summary,
              sources=["image","trajectory_geometry","sensor_and_command_history"],mean_weight=probabilities.mean((0,2)).tolist()))
    print(summary)
if __name__=="__main__":run()

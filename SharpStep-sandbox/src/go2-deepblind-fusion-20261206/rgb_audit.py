"""Re-score all archived RGB controls on the identical strong validation images."""
import collections
import numpy as np
import torch
from study_data import HERE, PREVIOUS, ARMS, Inputs, save_json, write_rows
from screen import configure, SEEDS, mean_mse
from fit_study import build_model
from architecture_control import OldRGB
from pipeline import Pipeline
from data import read

@torch.inference_mode()
def main():
    configure();val=Inputs("validation"); rows=[]
    def add(model,seed,scores):
        for (i,j),m in zip(val.hard,scores,strict=True):
            r=val.routes[i].r
            rows.append(dict(model=model,seed=seed,family=r["family"],route=r["key"],frame=r["ids"][j],mse=float(m)))
    old=PREVIOUS.parent/"go2-deblur-multimodal-20261204"
    for arch in ("blind","naf","gyro"):
        name=f"{arch}-a1-w16"
        pipe=Pipeline(name)
        scores=[]
        for i,j in val.hard:
            r=val.routes[i]
            out,_=pipe.restore(r.x[j],None,(r.r["ids"][j]+.5)/30)
            scores.append(np.square(out.astype(float)-r.y[j]).mean())
        add("20261204-"+name,0,scores)
        del pipe
    keys={(val.routes[i].r["key"],val.routes[i].r["ids"][j]):(i,j) for i,j in val.hard}
    for model in ("blind","naf"):
        data=read(old/f"authors-validation-amended-{model}.json")["records"]
        scores={(r["key"],int(r["frame"])):float(r["mse"]) for r in data}
        add("author-"+model,0,[scores[route,frame] for route,frame in keys])
    from screen import best_rgb
    _, candidates=best_rgb()
    for arch in candidates:
        for seed in (642501,642502,642503):
            net=OldRGB() if arch=="oldrgb" else build_model(arch)
            net.cuda().eval()
            net.load_state_dict(torch.load(PREVIOUS/"fits"/f"{arch}-A-{seed}"/"best.pt",weights_only=True,map_location="cpu"))
            scores=[]
            for n in range(0,len(val.hard),4):
                ids=val.hard[n:n+4]
                args,ref=val.batch([(i,j,0,0) for i,j in ids],"rgb")
                x,xy,p,s,c=args
                if arch=="inverse":p=p[:,None].expand(-1,3,-1,-1,-1)
                out=net(x,xy,p,s,c,c[:,:,:12])
                scores.extend((out.mul(255).clamp(0,255).round()-ref.mul(255).round()).square().mean((1,2,3)).tolist())
            add("archived-"+arch,seed,scores)
    write_rows(HERE/"diagnostics/rgb-candidates.csv",rows)
    detail=collections.defaultdict(dict)
    for model,seed in sorted({(r["model"],r["seed"]) for r in rows}):
        detail[model][seed]=mean_mse([r for r in rows if r["model"]==model and r["seed"]==seed])
    means={m:float(np.mean(list(v.values()))) for m,v in detail.items()}
    save_json(HERE/"diagnostics/rgb-candidates.json",dict(by_seed=detail,mean=means,winner=min(means,key=means.get)))
    print(means,flush=True)
if __name__=="__main__":main()

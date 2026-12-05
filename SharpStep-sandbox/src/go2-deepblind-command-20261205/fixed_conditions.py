"""Evaluate counterfactuals using an identical shared RGB encoder for each frame."""
import csv
from contextlib import ExitStack
from time import monotonic
import torch
from envrun import ROOT
from bank import FLAGS
from fit_study import where,method,build_model

@torch.inference_mode()
def run(bank,split,lock,name,seed,conditions,folder):
    from evaluate_study import metrics,sha
    arch,arm=name.split("-")
    weight=where(arch,arm,seed)/"best.pt"
    assert sha(weight)==lock["checkpoint_hashes"][name][str(seed)]
    model=build_model(arch).cuda().eval()
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    writer={};temp={}
    todo=[q for q in conditions if not (folder/f"{name}.{seed}.{q[0]}.csv").exists()]
    if not todo:return
    start=monotonic()
    with ExitStack() as stack:
        for label,*_ in todo:
            path=folder/f"{name}.{seed}.{label}.csv"
            temp[label]=path
            f=stack.enter_context(path.with_suffix(".tmp").open("w"))
            writer[label]=csv.writer(f)
            writer[label].writerow(["family","route","kind","frame","strength","strong","change","mse","psnr","ssim"])
        for begin in range(0,len(bank.keys),6):
            keys=bank.keys[begin:begin+6]
            picks=[(i,j,0,0) for i,j in keys]
            model.shared_rgb=None
            for n,(label,pose,direct,intervention,constant) in enumerate(todo):
                args,target=bank.batch(picks,arm,method(arch),pose_flags=FLAGS[pose],direct_flags=FLAGS[direct],mode=intervention)
                if n==0:model.shared_rgb=model.image_features(args[0])
                hook=None
                if constant:
                    means=torch.tensor(lock["gates"][str(seed)],device="cuda").logit()
                    hook=model.gate.register_forward_hook(lambda m,inps,out:means.expand_as(out))
                prediction=model(*args)
                if hook:hook.remove()
                mse=metrics(prediction,target,False)[0]
                for (i,j),val in zip(keys,mse):
                    r=bank.routes[i]
                    writer[label].writerow([r.r["family"],r.r["key"],r.r["kind"],r.r["ids"][j],r.strength[j],int(r.strength[j]>=4.37),int(r.change[j]),val,None,None])
            if begin and begin%1200==0:
                print(split,name,seed,"paired interventions",begin,"/",len(bank.keys),flush=True)
    for path in temp.values():path.with_suffix(".tmp").replace(path)
    print(split,name,seed,"paired interventions complete",len(todo),round(monotonic()-start,1),flush=True)

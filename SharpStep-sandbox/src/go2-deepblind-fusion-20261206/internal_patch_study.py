"""Develop the cross-scale patch adaptation and test its retrieval path on validation."""
from copy import copy
from collections import defaultdict
import argparse
import numpy as np
import torch
from study_data import HERE,ARMS,save_json,write_rows
from screen import configure, SEEDS, SIDE, BATCH, archive_state, score
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from optical_screen import trial2
from internal_patch_model import InternalPatchFusion
from convergence_validation import compare,load_frames,PAIRS
from data import read

ROOT=HERE/"internal-patches"
def smoke(data):
    torch.manual_seed(126206)
    n=InternalPatchFusion().cuda()
    i,j=data.hard[0];args,y=data.batch([(i,j,0,0),(i,j,24,16)],"full",SIDE)
    others=[x.clone() for x in args]
    others[3]=torch.zeros_like(args[3]);others[4]=torch.zeros_like(args[4])
    pred=n(*args)
    if pred.shape!=y.shape:raise RuntimeError(pred.shape)
    loss=(pred-y).square().mean();loss.backward()
    gradients={k:float(v.weight.grad.norm()) for k,v in (("matching",n.describe),("donor_values",n.value),("sensor",n.sensor[0]),("commands",n.command[0]),("pose",n.shift))}
    if not all(np.isfinite(v) and v>0 for v in gradients.values()):raise RuntimeError(gradients)
    with torch.no_grad():
        true=n(*args);repeat=n(*args)
        torch.testing.assert_close(true,repeat,atol=0,rtol=0)
        changes={m:float((true-n(*args,mode=m)).abs().mean()) for m in ("same_scale","no_optical_weight","no_transfer")}
        changes["without_histories"]=float((true-n(*others)).abs().mean())
        full,_=data.batch([(i,j,0,0)],"full");out=n(*full)
        if out.shape!=full[0].shape or not out.isfinite().all() or min(changes.values())<=0:raise ValueError(changes)
    save_json(ROOT/"smoke.json",dict(gradients=gradients,changes=changes,full_size=list(out.shape),parameters=sum(p.numel() for p in n.parameters())))

@torch.inference_mode()
def evaluate():
    val=DevelopmentInputs("development_validation");new=copy(val);new.hard=val.new_hard
    outputs=[];effects=[];seed=SEEDS[0]
    for split,data in (("historical",GeometryInputs("validation")),("maneuvers",new)):
        frames={}
        for arm in ARMS:
            weights=ROOT/"fits"/f"recurrence-{arm}-{seed}";net=InternalPatchFusion().cuda().eval()
            net.load_state_dict(torch.load(weights/"best.pt",weights_only=True,map_location="cpu"))
            path=weights/"validation.csv" if split=="historical" else ROOT/"maneuver-validation"/(arm+".csv")
            if not path.is_file():write_rows(path,score(net,data,arm))
            frames[arm]=load_frames(path)
            if arm!="full":continue
            families=defaultdict(list)
            for i,j in data.hard:families[data.routes[i].r["family"]].append((i,j))
            if len(families)<2:raise ValueError(split)
            all_ids=list(data.hard)
            for mode in ("same_scale","no_optical_weight","no_transfer","foreign_history"):
                dest=ROOT/"interventions"/f"{split}-{mode}.csv"
                if not dest.is_file():
                    rec=[]
                    for start in range(0,len(all_ids),4):
                        ids=all_ids[start:start+4];args,ref=data.batch([(i,j,0,0) for i,j in ids],arm)
                        if mode=="foreign_history":
                            def donor(i,j):
                                other=[(a,b) for a,b in all_ids if data.routes[a].r["family"]!=data.routes[i].r["family"]]
                                return min(other,key=lambda ab:abs(data.routes[ab[0]].strength[ab[1]]-data.routes[i].strength[j]))
                            pairs=[(*donor(i,j),0,0) for i,j in ids];foreign,_=data.batch(pairs,arm)
                            pred=net(*args[:3],*foreign[3:])
                        else:pred=net(*args,mode=mode)
                        errs=(pred.mul(255).clamp(0,255).round()-ref.mul(255).round()).square().mean((1,2,3))
                        for (i,j),m in zip(ids,errs.tolist()):
                            r=data.routes[i].r;rec.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],mse=m))
                    write_rows(dest,rec)
                effects.append(dict(split=split,condition=mode,**compare(load_frames(dest),frames["full"])))
        for a,b in PAIRS:outputs.append(dict(split=split,base=a,arm=b,**compare(frames[a],frames[b])))
    write_rows(ROOT/"validation-gains.csv",outputs);write_rows(ROOT/"intervention-gains.csv",effects)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("smoke","all","evaluate"));mode=p.parse_args().phase
    configure()
    if mode!="evaluate":
        val=GeometryInputs("validation");smoke(val)
        if mode=="all":
            tr=DevelopmentInputs("train");init=archive_state()
            for arm in ARMS:trial2("recurrence",arm,SEEDS[0],tr,val,init,role=ROOT,model_factory=InternalPatchFusion)
    if mode!="smoke":
        evaluate()
        from followup_jobs import publish
        publish()

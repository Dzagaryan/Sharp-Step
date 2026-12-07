"""Cross geometry quality with the five direct input arms on identical data and training budgets."""
import argparse
from copy import copy
from pathlib import Path
import numpy as np
import torch
from study_data import HERE, ARMS, motion_maps, save_json, write_rows
from screen import configure, SEEDS, BATCH, SIDE, archive_state, score
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from optical_fusion import OpticalFusion
from convergence_validation import compare, load_frames, PAIRS
from selection import digest
import optical_screen

ROOT=HERE/"geometry-and-inputs"
SEED=SEEDS[0]
def geometry_view(dataset):
    view=copy(dataset)
    view.paths=[];view.rotation=[]
    for route in dataset.routes:
        truth=route.truth.copy()
        if not np.all(np.isfinite(truth)) or np.abs(truth[:,2]).max()>1e-6:raise ValueError(route.r["key"])
        view.paths.append(motion_maps(truth,False))
        truth[:,:,:3]=0
        view.rotation.append(motion_maps(truth,False))
    return view

def audit(tr,oracle):
    rng=np.random.default_rng(SEED);other=np.random.default_rng(SEED);masks=np.random.default_rng(SEED+40)
    seen=set();changed=0;rows=0
    for _ in range(32):
        ids=tr.sample(rng,BATCH,SIDE)
        if ids!=oracle.sample(other,BATCH,SIDE):raise ValueError("Different training examples")
        keep=masks.random((BATCH,3))>=.05
        for arm in ARMS:
            a,r=tr.batch(ids,arm,SIDE,device="cpu",dropout=keep)
            b,s=oracle.batch(ids,arm,SIDE,device="cpu",dropout=keep)
            for k,(u,v) in enumerate(zip((*a,r),(*b,s))):
                if k!=2 or arm=="rgb":torch.testing.assert_close(u,v,rtol=0,atol=0)
            if arm!="rgb":
                for j,enabled in enumerate(keep[:,0]):
                    if not enabled:torch.testing.assert_close(a[2][j],b[2][j],rtol=0,atol=0)
                    elif not torch.equal(a[2][j],b[2][j]):changed+=1
            rows+=len(r)
        seen.update(tr.routes[i].r["family"] for i,j,x,y in ids)
    if changed==0:raise ValueError("Unchanged paths")
    save_json(ROOT/"source-audit.json",dict(examples_across_arms=rows,training_families_sampled=len(seen),changed_enabled_fields=changed,
              starting_seed=SEED,training_protocol=digest(ROOT/"protocol.txt")))

def weights(steps,source,arm):
    if source=="predicted" or arm=="rgb":root=HERE/("calibration" if steps==1200 else "long-budget")
    else:root=ROOT/str(steps)
    return root/"fits"/f"usr-{arm}-{SEED}"

def train(steps,tr,va):
    optical_screen.STEPS=steps
    optical_screen.CHECKS=(200,600,1200) if steps==1200 else (600,1200,2400,3600,4800)
    init=archive_state()
    for arm in ARMS:
        if arm!="rgb":optical_screen.trial2("usr",arm,SEED,tr,va,init,role=ROOT/str(steps))

def filename(steps,split,trained,at_test,arm):
    if arm=="rgb":trained=at_test="predicted"
    if trained==at_test and split=="historical":return weights(steps,trained,arm)/"validation.csv"
    regime="calibration" if steps==1200 else "long-budget"
    if trained==at_test=="predicted" and split=="maneuvers":
        return HERE/regime/"maneuver-validation"/f"{regime}-usr-{arm}.csv"
    return ROOT/str(steps)/"frames"/f"{split}-{trained}-{at_test}-{arm}.csv"

def assess(steps,banks,all_trained):
    for trained in (("predicted","true") if all_trained else ("predicted",)):
        for arm in ARMS:
            folder=weights(steps,trained,arm)
            if not (folder/"done.json").is_file():raise ValueError(folder)
            net=None
            for split,data in banks.items():
                for test in ("predicted","true"):
                    dest=filename(steps,split,trained,test,arm)
                    if dest.is_file():continue
                    if net is None:
                        net=OpticalFusion("usr").cuda().eval()
                        net.load_state_dict(torch.load(folder/"best.pt",weights_only=True,map_location="cpu"))
                    write_rows(dest,score(net,data[test],arm))
            del net

def summarize(steps,all_trained):
    metrics=[];changes=[];interactions=[]
    for split in ("historical","maneuvers"):
        sets={};fam_keys=None
        for t in (("predicted","true") if all_trained else ("predicted",)):
            for v in ("predicted","true"):
                for arm in ARMS:
                    path=filename(steps,split,t,v,arm)
                    vals=load_frames(path)
                    if fam_keys is None:fam_keys=vals.keys()
                    if vals.keys()!=fam_keys:raise ValueError(path)
                    sets[t,v,arm]=vals
                    fam=sorted({key[0] for key in vals})
                    means=[np.mean([z for k,z in vals.items() if k[0]==f]) for f in fam]
                    metrics.append(dict(split=split,trained=t,test=v,arm=arm,mse=np.mean(means),frames=len(vals),families=len(fam),
                                        file=str(path.relative_to(HERE))))
        for arm in ARMS:
            if arm=="rgb":continue
            for tr in (("predicted","true") if all_trained else ("predicted",)):
                delta=compare(sets[tr,"predicted",arm],sets[tr,"true",arm])
                changes.append(dict(split=split,base_arm=arm,arm=arm,contrast="true_swap_fixed_"+tr,**delta))
            if all_trained:
                delta=compare(sets["predicted","predicted",arm],sets["true","true",arm])
                changes.append(dict(split=split,base_arm=arm,arm=arm,contrast="true_retrained",**delta))
        folds=sorted({k[0] for k in fam_keys})
        draws=np.random.default_rng(126206).integers(len(folds),size=(20000,len(folds)))
        for a,b in PAIRS:
            paired={}
            for tr in (("predicted","true") if all_trained else ("predicted",)):
                old,new=sets[tr,tr,a],sets[tr,tr,b]
                delta=compare(old,new)
                changes.append(dict(split=split,base_arm=a,arm=b,contrast="signal_"+tr,**delta))
                v=np.array([[np.mean([s[k] for k in fam_keys if k[0]==f]) for f in folds] for s in (old,new)])
                paired[tr]=(delta["gain"],100*(1-v[1][draws].mean(1)/v[0][draws].mean(1)))
            if all_trained:
                p,x=paired["predicted"];q,y=paired["true"];lo,hi=np.quantile(y-x,[.025,.975])
                interactions.append(dict(split=split,base=a,arm=b,predicted_gain=p,true_gain=q,difference_pp=q-p,low=lo,high=hi,frames=len(fam_keys),families=len(folds)))
    path=ROOT/str(steps)
    write_rows(path/"metrics.csv",metrics);write_rows(path/"comparisons.csv",changes)
    if all_trained:write_rows(path/"interactions.csv",interactions)
    print(steps,"actual scores",len(metrics),len(changes),len(interactions),flush=True)

def main():
    configure()
    tr=DevelopmentInputs("train");true_train=geometry_view(tr);audit(tr,true_train)
    old=GeometryInputs("validation");man=DevelopmentInputs("development_validation");man.hard=man.new_hard
    banks={k:{"predicted":d,"true":geometry_view(d)} for k,d in (("historical",old),("maneuvers",man))}
    for steps in (1200,4800):
        assess(steps,banks,False);summarize(steps,False)
    for steps in (1200,4800):
        train(steps,true_train,banks["historical"]["true"])
        assess(steps,banks,True);summarize(steps,True)
        from followup_jobs import publish
        publish()

if __name__=="__main__":main()

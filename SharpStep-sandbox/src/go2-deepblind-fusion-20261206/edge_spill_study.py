"""Matched training of the estimated light spill with and without training-only sharp border targets."""
import argparse
from unittest.mock import patch

import numpy as np
import torch

import optical_screen
from convergence_validation import compare, load_frames, PAIRS
from development_inputs import DevelopmentInputs
from edge_spill import SpillRestorer, REGIMES, MARGIN
from extended_data import GeometryInputs
from screen import configure, SEEDS, BATCH, SIDE, STEPS, archive_state, best_rgb, ARCHIVE_SEED, score
from selection import digest
from shutter_visibility import rows, subsets
from study_data import ARMS, HERE, PREVIOUS, save_json, write_rows
from data import read

ROOT=HERE/"edge-spill"
SEED=SEEDS[0]


def surrounding_targets(data,picks,side,device):
    labels=[]; masks=[]
    for i,j,x,y in picks:
        route=data.routes[i]
        h,w=route.y.shape[1:3]
        xx=np.arange(x-MARGIN,x+side+MARGIN)
        yy=np.arange(y-MARGIN,y+side+MARGIN)
        valid=(yy[:,None]>=0)&(yy[:,None]<h)&(xx[None]>=0)&(xx[None]<w)
        valid[MARGIN:-MARGIN,MARGIN:-MARGIN]=False
        # Both mapped and ordinary arrays support basic slicing. A real external pixel
        # beyond the whole source image is never replaced with an invented target.
        label=np.zeros((len(yy),len(xx),3),dtype="u1")
        y0,y1=max(0,y-MARGIN),min(h,y+side+MARGIN)
        x0,x1=max(0,x-MARGIN),min(w,x+side+MARGIN)
        label[y0-y+MARGIN:y1-y+MARGIN,x0-x+MARGIN:x1-x+MARGIN]=route.y[j,y0:y1,x0:x1]
        labels.append(label);masks.append(valid)
    return (torch.as_tensor(np.asarray(labels),device=device).permute(0,3,1,2).float()/255,
            torch.as_tensor(np.asarray(masks),device=device))


def auxiliary(net,ref,data,picks,args):
    if net.recipe=="spill_image":
        return ref.new_zeros(())
    labels,keep=surrounding_targets(data,picks,ref.shape[-1],ref.device)
    error=(net.exterior_prediction-labels).square().mean(1)
    return .05*error[keep].mean() if keep.any() else ref.new_zeros(())


def smoke():
    configure();torch.manual_seed(SEED)
    val=GeometryInputs("validation")
    # Identity and the finite trajectory must both yield complete images.
    picks=[(*val.hard[0],0,0),(*val.hard[1],40,40)]
    args,target=val.batch(picks,"full",SIDE,device="cpu")
    labels,valid=surrounding_targets(val,picks,SIDE,"cpu")
    assert valid[0,:MARGIN].sum()==0 and valid[0,:,:MARGIN].sum()==0
    assert valid[:,MARGIN:-MARGIN,MARGIN:-MARGIN].count_nonzero()==0
    assert valid[1].sum()==(SIDE+2*MARGIN)**2-SIDE**2
    for n,(i,j,x,y) in enumerate(picks):
        torch.testing.assert_close(labels[n,:,MARGIN:-MARGIN,MARGIN:-MARGIN],target[n],rtol=0,atol=0)
        if x>=MARGIN and y>=MARGIN:
            expected=val.routes[i].y[j,y-1,x:x+SIDE].astype("f4")/255
            np.testing.assert_array_equal(labels[n,:,MARGIN-1,MARGIN:-MARGIN].T.numpy(),expected)
    net=SpillRestorer("spill_supervised")
    pred=net(*args)
    core=(pred-target).square().mean()
    extra=auxiliary(net,target,val,picks,args)
    pars=[net.spill_commands[0].weight,net.spill_sensors[0].weight,net.field[-1].weight,net.exterior[-1].weight]
    rgb_grad=[float(g.norm()) for g in torch.autograd.grad(core,pars,retain_graph=True)]
    if not torch.isfinite(extra) or extra.item()<=0 or min(rgb_grad)<=0:
        raise ValueError((extra,rgb_grad))
    (core+extra).backward()
    net.eval()
    with torch.inference_mode():
        old=net(*args,disable_spill=True)
        changed=(pred-old).abs().mean().item()
        packet,_=val.batch([(*val.hard[0],0,0)],"rgb",device="cpu")
        full=net(*packet)
        if full.shape!=(1,3,216,384) or not full.isfinite().all() or changed<=0:
            raise ValueError((full.shape,changed))
        net.recipe="spill_image"
        if auxiliary(net,target,val,picks,args).item()!=0:
            raise ValueError("RGB-only training objective")
    save_json(ROOT/"smoke.json",dict(parameters=sum(p.numel() for p in net.parameters()),shape=list(full.shape),rgb_gradients=rgb_grad,
              spill_changes_output=changed,sharp_aux_loss=extra.item(),valid_training_border_pixels=valid.sum((1,2)).tolist()))


def register():
    arch,_=best_rgb()
    pretrained=PREVIOUS/"fits"/f"{arch}-A-{ARCHIVE_SEED}"/"best.pt"
    paths=[HERE/"edge_spill.py",HERE/"edge_spill_study.py",ROOT/"protocol.txt",ROOT/"smoke.json",HERE/"outer_field.py",
           HERE/"optical_screen.py",HERE/"development_inputs.py",HERE/"outer-radiance/optical-gains.csv",pretrained]
    lock=dict(files={str(p):digest(p) for p in paths},seed=SEED,steps=STEPS,batch=BATCH,crop=SIDE,arms=list(ARMS),training=list(REGIMES))
    if (ROOT/"registration.json").exists() and read(ROOT/"registration.json")!=lock:
        raise ValueError("Spill pilot registration changed")
    save_json(ROOT/"registration.json",lock)


def train():
    register()
    tr=DevelopmentInputs("train");va=GeometryInputs("validation");init=archive_state()
    with patch.object(optical_screen,"auxiliary",auxiliary):
        for regime in REGIMES:
            for arm in ARMS:
                optical_screen.trial2(regime,arm,SEED,tr,va,init,role="edge-spill",model_factory=SpillRestorer)


@torch.inference_mode()
def evaluate():
    val=DevelopmentInputs("development_validation");val.hard=val.new_hard
    scored={}
    class Off(torch.nn.Module):
        def __init__(self,net):
            super().__init__();self.net=net
        def forward(self,*args):
            return self.net(*args,disable_spill=True)
    for a in ARMS:
        scored["fixed_edge",a]=load_frames(HERE/"outer-field/validation"/("fixed_edge-"+a+".csv"))
    for name in REGIMES:
        for a in ARMS:
            dest=ROOT/"validation"/(name+"-"+a+".csv")
            off=ROOT/"validation"/(name+"-disabled.csv")
            if not dest.is_file() or a=="full" and not off.is_file():
                net=SpillRestorer(name).cuda().eval()
                net.load_state_dict(torch.load(ROOT/"fits"/f"{name}-{a}-{SEED}"/"best.pt",map_location="cpu",weights_only=True))
                if not dest.is_file():write_rows(dest,score(net,val,a))
                if a=="full" and not off.is_file():write_rows(off,score(Off(net),val,a))
                del net
            scored[name,a]=load_frames(dest)
            if a=="full":scored[name,"disabled"]=load_frames(off)
    labels=rows(HERE/"shutter-visibility/development_validation-frames.csv")
    full_keys={(r["family"],r["route"],r["frame"]) for r in labels}
    if any(set(scores)!=full_keys for scores in scored.values()):
        raise ValueError("Different frame selection between arms")
    out=[]
    for group,part in subsets(labels).items():
        kk=[(r["family"],r["route"],r["frame"]) for r in part]
        def add(m0,a0,m1,a1):
            values=[{k:scored[m,a][k] for k in kk} for m,a in ((m0,a0),(m1,a1))]
            out.append(dict(group=group,old=m0,base=a0,new=m1,arm=a1,**compare(*values)))
        for m in REGIMES:
            for a,b in PAIRS:add(m,a,m,b)
            add(m,"disabled",m,"full")
            for a in ARMS:add("fixed_edge",a,m,a)
        for a in ARMS:add(REGIMES[0],a,REGIMES[1],a)
    write_rows(ROOT/"validation-gains.csv",out)
    from pilot_restore import replay
    replay(REGIMES)
    from followup_jobs import publish
    publish()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("smoke","register","train","evaluate","queue"))
    phase=p.parse_args().phase
    configure()
    if phase=="queue":
        from contrast_queue import series
        series("edge_spill_study.py","edge-spill",("outer-field/validation-gains.csv","edge-spill/registration.json"))
    else:
        {"smoke":smoke,"register":register,"train":train,"evaluate":evaluate}[phase]()

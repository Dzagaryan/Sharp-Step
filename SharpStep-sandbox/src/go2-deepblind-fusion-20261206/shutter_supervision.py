"""Use the second physical exposure only as a forward-measurement training target."""
import argparse
import numpy as np
import torch
from exposure_operator import ExposureOperator
from phase_fusion import grids
from paired_exposure_training import PairedInputs, evaluate, fit
from extended_data import GeometryInputs
from screen import BATCH, SEEDS, archive_state, configure
from study_data import ARMS, HERE, motion_maps, save_json

MODES = ("selfshutter","crossshutter")
def observation_loss(pred, ref, observed, maps, xy, paired, exchange, details=False):
    """Both modes integrate the same targets, maps and reliability weights."""
    ids = torch.as_tensor(np.flatnonzero(paired), device=observed.device)
    if ids.numel()==0:
        return (pred.sum()*0, {}) if details else pred.sum()*0
    half=len(paired)
    targets=torch.cat((ids,ids+half))
    sources=torch.cat((ids+half,ids)) if exchange else targets
    h,w=pred.shape[-2:]
    with torch.no_grad():
        local,flow=grids(maps[targets],xy[targets],h,w)
        uv=local[None,None]+flow.flatten(3)
        limit=uv.new_tensor([w-1,h-1]).view(1,1,2,1)
        valid=((uv>=0)&(uv<=limit)).all(2).all(1).reshape(-1,1,h,w)
        op=ExposureOperator.from_grid(uv,h,w)
        measured=observed[targets]
        expected=op.apply(ref[targets])
        mismatch=(expected-measured).square().mean(1,keepdim=True)
        weight=valid/(1+mismatch/(10/255)**2)
    result=((op.apply(pred[sources])-measured).square()*weight).sum()/(pred.shape[1]*weight.sum().clamp_min(1))
    if details:
        return result, dict(valid=float(valid.float().mean()), mean_weight=float(weight.mean()), pairs=len(ids))
    return result

class ShutterInputs(PairedInputs):
    def __init__(self, split):
        super().__init__(split)
        self.truth_maps={}
    def supervision(self,pred,ref,args,paired,exchange,details=False):
        for i,j,x,y in self.last_picks:
            if i not in self.truth_maps:
                self.truth_maps[i]=motion_maps(self.routes[i].truth,False)
        maps=torch.as_tensor(np.stack([self.truth_maps[i][j] for i,j,_,_ in self.last_picks]),device=pred.device)
        return observation_loss(pred,ref,args[0],maps,args[1],paired,exchange,details)

def smoke(train):
    rng=np.random.default_rng(SEEDS[0])
    for step in range(24):
        args,ref,paired=train.matched_batch(rng,"rgb",np.ones((BATCH,3),bool))
        if any(paired) and not all(paired):break
    else:raise ValueError("Need a batch with both paired and unpaired images")
    half=BATCH//2
    keep=torch.as_tensor(paired,device=ref.device)
    torch.testing.assert_close(ref[:half][keep],ref[half:][keep],rtol=0,atol=0)
    # The RGB control sees identity maps and zero histories during training, too.
    ident=torch.eye(3,device=ref.device).expand_as(args[2])
    torch.testing.assert_close(args[2],ident,rtol=0,atol=0)
    if args[3].count_nonzero() or args[4].count_nonzero():raise ValueError("Unexpected RGB telemetry")
    shared_a=train.supervision(ref,ref,args,paired,False)
    shared_b=train.supervision(ref,ref,args,paired,True)
    torch.testing.assert_close(shared_a,shared_b,rtol=0,atol=0)
    pred=args[0].detach().clone().requires_grad_()
    own=train.supervision(pred,ref,args,paired,False)
    crossed,info=train.supervision(pred,ref,args,paired,True,True)
    other=train.supervision(torch.cat((pred[half:],pred[:half])),ref,args,paired,False)
    torch.testing.assert_close(crossed,other,rtol=1e-6,atol=1e-9)
    crossed.backward()
    norms=pred.grad.flatten(1).norm(dim=1)
    if not torch.all(norms[keep.repeat(2)]>0) or torch.any(norms[~keep.repeat(2)]!=0):raise RuntimeError("Unexpected gradient")
    if float(abs(crossed.detach()-own.detach()))<=1e-8 or not 0<info["valid"]<=1:raise RuntimeError("Degenerate forward test")
    save_json(HERE/"shutter-supervision/smoke.json",dict(**info,own=own.item(),other=crossed.item(),paired_sharp_loss=shared_a.item(),gradient=norms.tolist()))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("smoke","all","evaluate"))
    action=p.parse_args().phase
    configure()
    if action!="evaluate":
        train=ShutterInputs("train")
        smoke(train)
        if action=="all":
            val=GeometryInputs("validation");init=archive_state()
            for arm in ARMS:
                for regime in MODES:fit(regime,arm,SEEDS[0],train,val,init)
    if action!="smoke":
        evaluate(SEEDS[0],MODES)

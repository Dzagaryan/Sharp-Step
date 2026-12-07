"""Fit capacity-matched RGB and conditioned models on the same natural and synthetic close-camera crops."""
import argparse
from copy import copy
from hashlib import blake2b
from unittest.mock import patch
import csv
import numpy as np
import torch
import torch.nn.functional as F

from near_walls import ROOT
from depth_range import DepthRangeFusion,local_operator
from exposure_operator import ExposureOperator
from study_data import HERE,ARMS,motion_maps,write_rows,save_json
from screen import configure, SEEDS, SIDE, archive_state, score
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from optical_fusion import OpticalFusion
from convergence_validation import compare,PAIRS,load_frames
import optical_screen

SEED=SEEDS[0]
REGIMES=("two_step","limited","wide")

class NearInputs(DevelopmentInputs):
    def __init__(self,split,mode):
        super().__init__(split);self.mode=mode;self.close={}
        for i in sorted({i for i,j in self.new_keys}):
            root=ROOT/split/self.routes[i].r["key"]
            if not (root/"ready.json").is_file():raise RuntimeError(root)
            self.close[i]={k:np.load(root/(k+".npy"),mmap_mode="r") for k in ("raw","sharp","depth")}
    def alternate(self,i,j,x,y):
        if i not in self.close or self.mode=="native":return False
        if self.mode=="close":return True
        key=np.asarray([SEED,i,j,x,y],dtype="<i8").tobytes()
        return blake2b(key,digest_size=1).digest()[0]<128
    def batch(self,picks,arm,side=None,device="cuda",dropout=None):
        args,ref=super().batch(picks,arm,side,device,dropout)
        for k,(i,j,x,y) in enumerate(picks):
            if self.alternate(i,j,x,y):
                for tag,arr in (("raw",args[0]),("sharp",ref)):
                    crop=self.close[i][tag][j,y:y+side if side else None,x:x+side if side else None]
                    arr[k]=torch.as_tensor(crop.copy(),device=device).permute(2,0,1)/255.
        return args,ref
    def depths(self,picks,side,device):
        out=[]
        for i,j,x,y in picks:
            bank=self.close[i]["depth"] if self.alternate(i,j,x,y) else self.depth[i]
            out.append(bank[j,y//2:(y+side)//2 if side else None,x//2:(x+side)//2 if side else None].astype("f4"))
        return torch.as_tensor(np.stack(out),device=device)[:,None]


def auxiliary(net,ref,data,picks,args,mask=None):
    if not isinstance(net,DepthRangeFusion):return ref.new_zeros(())
    depth=data.depths(picks,SIDE,ref.device);ok=depth.isfinite()&(depth>0)
    if not ok.any():return ref.new_zeros(())
    return .001*F.smooth_l1_loss(net.supervision["log_depth"][ok],depth[ok].clamp(.002,30).log())


def model(regime):
    return OpticalFusion("usr") if regime=="two_step" else DepthRangeFusion(regime)


def smoke():
    configure();torch.manual_seed(SEED)
    h,w=24,30;origin=torch.tensor([[41.,22.]])
    path=np.zeros((1,5,6));path[0,:,1]=np.linspace(-.003,.003,5);path[0,:,5]=np.linspace(-.008,.008,5)
    dense=motion_maps(path,False);path[:,:,:3]=0;rot=motion_maps(path,False)
    maps=torch.tensor(np.stack((dense,rot),axis=1));x=torch.rand(1,3,h,w);v=torch.randn_like(x)
    checks={}
    for z in (.008,.25,1.5,4.):
        op,mass=local_operator(maps,origin,x.new_full((1,1,h,w),z))
        lhs=(op.apply(x)*v).sum();rhs=(x*op.adjoint(v)).sum()
        torch.testing.assert_close(lhs,rhs,rtol=3.e-5,atol=2.e-5)
        plain=ExposureOperator(maps[:,1]+(maps[:,0]-maps[:,1])*1.5/z,origin,h,w)
        interior=mass.expand_as(x)>.9999
        if interior.any():torch.testing.assert_close(op.apply(x)[interior],plain.apply(x)[interior],atol=5.e-4,rtol=0)
        t=op.apply(torch.ones_like(x))
        torch.testing.assert_close(t[mass.expand_as(t)>0],torch.ones_like(t)[mass.expand_as(t)>0],atol=1.e-5,rtol=0)
        checks[str(z)]=dict(min_coverage=float(mass.min()),max_coverage=float(mass.max()),adjoint_error=float((lhs-rhs).abs()))
    # At 8 mm a 3-mm lateral excursion exceeds a small crop. Independently
    # compare the exact inverse on a close plane with all nine views present.
    tiny=np.zeros((1,5,6));tiny[0,:,1]=np.linspace(-.00006,.00006,5)
    close=torch.tensor(motion_maps(tiny,False));identity=torch.eye(3).repeat(1,9,1,1)
    both=torch.stack((close,identity),dim=1);z=.008
    op,mass=local_operator(both,origin,x.new_full((1,1,h,w),z))
    keep=mass.expand_as(x)>.9999
    if keep.sum()<x.numel()//2:raise ValueError("Too few common close-plane rays")
    plain=ExposureOperator(identity+(close-identity)*1.5/z,origin,h,w)
    torch.testing.assert_close(op.apply(x)[keep],plain.apply(x)[keep],atol=5.e-4,rtol=0)
    checks["close_pixel_replay"]=dict(channels=int(keep.sum()),max_abs_error=float((op.apply(x)-plain.apply(x))[keep].abs().max()))
    # Some poses can pass behind the centre plane. Their rays must have zero mass.
    tiny[0,:,1]=0.;tiny[0,:,0]=np.array([.012,.011,0.,.011,.012])
    clipped=torch.tensor(motion_maps(tiny,False))
    op,mass=local_operator(torch.stack((clipped,identity),1),origin,x.new_full((1,1,h,w),z))
    if not mass.isfinite().all() or mass.max()>.751 or mass.min()<=0:raise ValueError(("Behind camera mask",mass.min(),mass.max()))
    checks["behind_camera"]=dict(minimum_mass=float(mass.min()),maximum_mass=float(mass.max()))
    data=GeometryInputs("validation");args,tar=data.batch([(*data.hard[0],10,10)],"full",SIDE,device="cpu")
    net=model("wide");out=net(*args)
    (out-tar).square().mean().backward()
    grad=float(net.depth_head.weight.grad.abs().max())
    if not np.isfinite(grad) or grad<=0:raise ValueError(grad)
    with torch.inference_mode():
        big,_=data.batch([(*data.hard[0],0,0)],"full",device="cpu")
        full=net(*big)
        if full.shape!=(1,3,216,384) or not full.isfinite().all():raise ValueError(full.shape)
    save_json(ROOT/"operator-smoke.json",dict(planes=checks,depth_rgb_gradient=grad,parameters=sum(p.numel() for p in net.parameters()),shape=list(full.shape)))

def fit():
    if not (ROOT/"operator-smoke.json").is_file():raise RuntimeError("Validate geometric inverse first")
    tr=NearInputs("train","mixed");va=GeometryInputs("validation");init=archive_state()
    with patch.object(optical_screen,"auxiliary",auxiliary):
        for regime in REGIMES:
            for arm in ARMS:optical_screen.trial2(regime,arm,SEED,tr,va,init,role=ROOT,model_factory=model)

@torch.inference_mode()
def known_depth(net,data,condition):
    results=[]
    for start in range(0,len(data.hard),2):
        chunk=data.hard[start:start+2];picks=[(*k,0,0) for k in chunk]
        args,ref=data.batch(picks,"full")
        if condition=="flat_1p5":
            depth=torch.full_like(ref[:,:1],1.5)
        else:
            label=data.depths(picks,None,ref.device)
            valid=label.isfinite()&(label>0)
            z=torch.where(valid,label,1.5).clamp(.002,30).log()
            depth=F.interpolate(z,size=ref.shape[-2:],mode="bilinear",align_corners=False).exp()
        y=net(*args,diagnostic_depth=depth).clamp(0,1).mul(255).round()
        mse=(y-ref.mul(255).round()).square().mean((1,2,3))
        for (i,j),v in zip(chunk,mse.tolist()):
            r=data.routes[i].r;results.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],mse=v))
    return results

def evaluate():
    val=NearInputs("development_validation","native");val.hard=val.new_hard
    with (ROOT/"strong-frames.csv").open() as f:
        labels={(r["family"],r["route"],r["frame"]):r for r in csv.DictReader(f) if r["split"]=="development_validation"}
    scores={};out=[];diagnostics={}
    for regime in REGIMES:
        for arm in ARMS:
            dest=ROOT/"fits"/f"{regime}-{arm}-{SEED}";net=model(regime).cuda().eval()
            net.load_state_dict(torch.load(dest/"best.pt",weights_only=True,map_location="cpu"))
            for cap in ("native","close"):
                val.mode=cap;file=ROOT/"frames"/f"{regime}-{arm}-{cap}.csv"
                if not file.is_file():write_rows(file,score(net,val,arm))
                scores[regime,arm,cap]=load_frames(file)
                if regime!="two_step" and arm=="full":
                    for condition in ("flat_1p5","true_center_depth"):
                        path=ROOT/"frames"/f"{regime}-{cap}-{condition}.csv"
                        if not path.is_file():write_rows(path,known_depth(net,val,condition))
                        diagnostics[regime,cap,condition]=load_frames(path)
            del net
    interventions=[]
    for cap in ("native","close"):
        for group in ("all","under_25cm","under_5cm"):
            field="original_median_depth" if cap=="native" else "median_depth"
            threshold={"all":np.inf,"under_25cm":.25,"under_5cm":.05}[group]
            keys={k for k,r in labels.items() if float(r[field])<threshold}
            if not keys:continue
            def record(r1,a,r2,b):
                values=compare({k:scores[r1,a,cap][k] for k in sorted(keys)},{k:scores[r2,b,cap][k] for k in sorted(keys)})
                if values["families"]<2:values["low"]=values["high"]=""
                out.append(dict(camera=cap,group=group,old=r1,new=r2,base=a,arm=b,**values))
            for regime in REGIMES:
                for a,b in PAIRS:record(regime,a,regime,b)
            for a in ARMS:
                record("limited",a,"wide",a);record("two_step",a,"wide",a)
            for regime in ("limited","wide"):
                for condition in ("flat_1p5","true_center_depth"):
                    r=compare({k:scores[regime,"full",cap][k] for k in sorted(keys)},
                              {k:diagnostics[regime,cap,condition][k] for k in sorted(keys)})
                    if r["families"]<2:r["low"]=r["high"]=""
                    interventions.append(dict(camera=cap,group=group,model=regime,depth_instead_of_prediction=condition,**r))
    write_rows(ROOT/"depth-interventions.csv",interventions)
    write_rows(ROOT/"validation-gains.csv",out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("step",choices=("smoke","train","evaluate"));s=p.parse_args().step;configure()
    {"smoke":smoke,"train":fit,"evaluate":evaluate}[s]()
    if s=="evaluate":
        from pilot_restore import replay
        replay(REGIMES)
        from followup_jobs import publish
        publish()

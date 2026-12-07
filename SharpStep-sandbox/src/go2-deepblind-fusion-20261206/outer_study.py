"""Compare two boundary conditions with identical capacity, working inputs and data."""
import argparse
import numpy as np
import torch

from outer_field import OuterField,REGIMES,extend,replication_adjoint
from study_data import HERE,ARMS,save_json,write_rows
from screen import configure,SEEDS,archive_state,score,SIDE
from optical_screen import trial2
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from convergence_validation import compare,load_frames,PAIRS
from shutter_visibility import subsets,rows

ROOT=HERE/"outer-field"
SEED=SEEDS[0]


def smoke():
    configure();torch.manual_seed(SEED)
    margin=12
    x=torch.randn(2,3,24,29,dtype=torch.float64);y=torch.randn(2,3,48,53,dtype=torch.float64)
    torch.testing.assert_close((extend(x,margin,"replicate")*y).sum(),(x*replication_adjoint(y,margin)).sum(),rtol=0,atol=2.e-11)
    from exposure_operator import ExposureOperator
    h,w=x.shape[-2:]; yy,xx=torch.meshgrid(torch.arange(h),torch.arange(w),indexing="ij")
    local=torch.stack((xx,yy)).double().flatten(1)[None,None].expand(2,5,-1,-1)
    shift=torch.linspace(-17.,17.,5,dtype=x.dtype)[None,:,None,None]
    grid=local+torch.cat([shift,shift*.3],2)
    square=ExposureOperator.from_grid(grid,h,w)
    rectangle=ExposureOperator.from_grid(grid+margin,h,w,(h+2*margin,w+2*margin))
    torch.testing.assert_close(rectangle.apply(extend(x,margin,"replicate")),square.apply(x),rtol=0,atol=2.e-13)
    observed=torch.randn_like(x)
    torch.testing.assert_close(replication_adjoint(rectangle.adjoint(observed),margin),square.adjoint(observed),rtol=0,atol=1.e-12)
    va=GeometryInputs("validation");args,ref=va.batch([(*va.hard[0],14,18),(*va.hard[1],20,22)],"full",SIDE,device="cpu")
    net=OuterField("free_edge");outputs={};grad={}
    for mode in (*REGIMES,"static_reflect"):
        net.zero_grad(set_to_none=True);pred=net(*args,mode=mode)
        if pred.shape!=ref.shape or not pred.isfinite().all():raise ValueError(mode)
        (pred-ref).square().mean().backward()
        grad[mode]=[float(t.weight.grad.norm()) for t in (net.sensors[0],net.commands[0],net.depth,net.priors[-1][-1])]
        if min(grad[mode])<=0:raise ValueError((mode,grad[mode]))
        outputs[mode]=pred.detach()
    differences={m:float((v-outputs["free_edge"]).abs().mean()) for m,v in outputs.items() if m!="free_edge"}
    if min(differences.values())<=1.e-7:raise ValueError(differences)
    with torch.inference_mode():
        packet,_=va.batch([(*va.hard[0],0,0)],"full",device="cpu")
        full=net(*packet)
        if full.shape!=(1,3,216,384) or not full.isfinite().all():raise ValueError(full.shape)
    save_json(ROOT/"smoke.json",dict(shape=list(full.shape),parameters=sum(p.numel() for p in net.parameters()),gradients=grad,
                                  output_differences=differences,replicate_adjoint_test=True,rectangular_matches_square_forward_and_adjoint=True))


def train():
    tr=DevelopmentInputs("train");va=GeometryInputs("validation");init=archive_state()
    for arch in REGIMES:
        for arm in ARMS:trial2(arch,arm,SEED,tr,va,init,role="outer-field",model_factory=OuterField)


@torch.inference_mode()
def intervention(net,data,mode,margin):
    output=[]
    for off in range(0,len(data.hard),2):
        chunk=data.hard[off:off+2];args,ref=data.batch([(*k,0,0) for k in chunk],"full")
        pred=net(*args,mode=mode,margin=margin).clamp(0,1).mul(255).round()
        mse=(pred-ref.mul(255).round()).square().mean((1,2,3))
        for (i,j),v,truncated in zip(chunk,mse.tolist(),net.outside_fraction.tolist(),strict=True):
            r=data.routes[i].r;output.append(dict(family=r["family"],route=r["key"],frame=r["ids"][j],mse=v,truncated_optical_sample_fraction=truncated))
    return output


def evaluate():
    val=DevelopmentInputs("development_validation");val.hard=val.new_hard
    scored={}
    for arch in REGIMES:
        for arm in ARMS:
            dest=ROOT/"fits"/f"{arch}-{arm}-{SEED}";net=OuterField(arch).cuda().eval()
            net.load_state_dict(torch.load(dest/"best.pt",map_location="cpu",weights_only=True))
            path=ROOT/"validation"/(arch+"-"+arm+".csv")
            if not path.is_file():write_rows(path,score(net,val,arm))
            scored[arch,arm]=load_frames(path)
            if arch=="free_edge" and arm=="full":
                for mode,margin in (("fixed_edge",12),("static_reflect",12),("free_edge",6),("free_edge",12),("free_edge",24)):
                    name=mode+str(margin)
                    path=ROOT/"interventions"/(name+".csv")
                    if not path.exists():write_rows(path,intervention(net,val,mode,margin))
                    scored[name,"full"]=load_frames(path)
    labels=rows(HERE/"shutter-visibility/development_validation-frames.csv")
    pairs=[]
    for group,part in subsets(labels).items():
        kk=[(r["family"],r["route"],r["frame"]) for r in part]
        if not kk:continue
        def add(m0,a,m1,b):
            obs=[{k:scored[m,t][k] for k in kk} for m,t in ((m0,a),(m1,b))]
            pairs.append(dict(group=group,old=m0,new=m1,base=a,arm=b,**compare(*obs)))
        for arch in REGIMES:
            for a,b in PAIRS:add(arch,a,arch,b)
        for a in ARMS:add("fixed_edge",a,"free_edge",a)
        for name in ("fixed_edge12","static_reflect12","free_edge6","free_edge24"):add(name,"full","free_edge","full")
    write_rows(ROOT/"validation-gains.csv",pairs)
    from pilot_restore import replay
    replay(REGIMES)
    from followup_jobs import publish
    publish()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("smoke","train","evaluate"));mode=p.parse_args().phase
    configure()
    {"smoke":smoke,"train":train,"evaluate":evaluate}[mode]()

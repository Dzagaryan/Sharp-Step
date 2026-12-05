"""Frozen full-frame linear RGB8 scoring and paired counterfactuals."""
import csv
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from envrun import ROOT,OLD
from data import read,dump
from bank import Bank,FLAGS
from fit_study import config,where,method,build_model
from interventions import attach,record
from pipeline import Pipeline
from author_scores import score
from deploy import Restorer,inference_config
from lock_selection import sha

def metrics(out,ref,all_metrics):
    x=out.clamp(0,1).mul(255).round()
    y=ref.mul(255).round()
    mse=(x-y).square().mean((1,2,3),dtype=torch.float64)
    if not all_metrics:return mse.tolist(),[None]*len(x),[None]*len(x)
    # skimage default uniform 7x7, sample covariance, valid region, data_range=255.
    # A normalized float64 sum avoids cancellation even on smooth regions.
    def avg(a):
        return F.avg_pool2d(a,7,1)
    x=x.to(torch.float64);y=y.to(torch.float64)
    ux,uy=avg(x),avg(y)
    norm=49/48
    vx=(avg(x*x)-ux*ux)*norm
    vy=(avg(y*y)-uy*uy)*norm
    cov=(avg(x*y)-ux*uy)*norm
    ssim=((2*ux*uy+6.5025)*(2*cov+58.5225)/((ux*ux+uy*uy+6.5025)*(vx+vy+58.5225))).mean((1,2,3))
    return mse.tolist(),(10*torch.log10(65025/mse.clamp_min(1e-12))).tolist(),ssim.tolist()

def verify_metrics():
    rng=np.random.default_rng(12645)
    a=rng.integers(10,245,(1,41,57,3),dtype="u1")
    b=np.clip(a.astype(int)+rng.integers(-8,9,a.shape),0,255).astype("u1")
    x,y=[torch.as_tensor(z,device="cuda").permute(0,3,1,2)/255 for z in (a,b)]
    ref=score(a[0],b[0]);got=[a[0] for a in metrics(x,y,True)]
    np.testing.assert_allclose(got,[ref[k] for k in ("mse","psnr","ssim")],atol=2e-8,rtol=0)

def example_ids(bank):
    picks={}
    for i,r in enumerate(bank.routes):
        if r.r["kind"]=="turn" and len(picks)<3:
            j=int(np.argmax(r.strength));picks[i,j]=r.r["family"]
    return picks

@torch.inference_mode()
def evaluate(bank,split,lock,name,seed,conditions,folder):
    arch,arm=name.split("-")
    weight=where(arch,arm,seed)/"best.pt"
    assert sha(weight)==lock["checkpoint_hashes"][name][str(seed)]
    model=build_model(arch).cuda().eval()
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    for label,pose,direct,intervention,constant in conditions:
        final=folder/f"{name}.{seed}.{label}.csv"
        if final.exists():continue
        show=split=="fresh" and label=="native" and lock["primary"][arm]==name and seed==lock["seeds"][0]
        examples=example_ids(bank) if show else {}
        hook=None
        if constant:
            mean=torch.tensor(lock["gates"][str(seed)],device="cuda").logit()
            hook=model.gate.register_forward_hook(lambda m,inps,out:mean.expand_as(out))
        all_metrics=label=="native"
        before=time.monotonic()
        tmp=final.with_suffix(".tmp")
        with tmp.open("w") as f:
            writer=csv.writer(f)
            writer.writerow(["family","route","kind","frame","strength","strong","change","mse","psnr","ssim"])
            for start in range(0,len(bank.keys),6):
                chunk=bank.keys[start:start+6]
                picks=[(i,j,0,0) for i,j in chunk]
                args,target=bank.batch(picks,arm,method(arch),pose_flags=FLAGS[pose],direct_flags=FLAGS[direct],mode=intervention)
                prediction=model(*args)
                m,p,s=metrics(prediction,target,all_metrics)
                for k,((i,j),mse,psnr,ssim) in enumerate(zip(chunk,m,p,s)):
                    r=bank.routes[i]
                    writer.writerow([r.r["family"],r.r["key"],r.r["kind"],r.r["ids"][j],r.strength[j],int(r.strength[j]>=4.37),int(r.change[j]),mse,psnr,ssim])
                    if (i,j) in examples:
                        dest=ROOT/"examples"/examples[i,j];dest.mkdir(exist_ok=True,parents=True)
                        rgb=prediction[k].mul(255).clamp(0,255).round().byte().permute(1,2,0).cpu().numpy()
                        Image.fromarray(rgb).save(dest/(arm+".png"))
                        for n,v in (("raw",r.x[j]),("sharp",r.y[j])):Image.fromarray(v).save(dest/(n+".png"))
                        dump(dest/"frame.json",dict(key=r.r["key"],frame=r.r["ids"][j],strength=r.strength[j]))
        tmp.replace(final)
        if hook:hook.remove()
        print(split,name,seed,label,len(bank.keys),round(time.monotonic()-before,1),flush=True)

def old_scores(bank,split,lock,folder):
    for key in lock["older"]:
        final=folder/(key+".0.native.csv")
        if final.exists():continue
        pipeline=Pipeline(key)
        with final.with_suffix(".tmp").open("w") as f:
            writer=csv.writer(f);writer.writerow(["family","route","kind","frame","strength","strong","change","mse","psnr","ssim"])
            for r in bank.routes:
                rec=record(r.r)
                preds=[];refs=[]
                for j,frame in enumerate(r.r["ids"]):
                    img,_=pipeline.restore(r.x[j],rec,(frame+.5)/30)
                    preds.append(img);refs.append(r.y[j])
                    if len(preds)==6 or j+1==len(r.x):
                        x,y=[torch.as_tensor(np.asarray(a),device="cuda").permute(0,3,1,2)/255 for a in (preds,refs)]
                        m,p,s=metrics(x,y,True)
                        for k in range(len(x)):
                            n=j-len(x)+1+k
                            writer.writerow([r.r["family"],r.r["key"],r.r["kind"],r.r["ids"][n],r.strength[n],int(r.strength[n]>=4.37),int(r.change[n]),m[k],p[k],s[k]])
                        preds=[];refs=[]
        final.with_suffix(".tmp").replace(final)
        print(split,key,"archived",flush=True)
def profiling(bank,lock):
    out={}
    selected=[(lock["primary"][arm],arm) for arm in "ABCD"]
    for name,arm in selected:
        arch=name.split("-")[0]
        engine=Restorer(arch,arm,lock["seeds"][0])
        times=[]
        for i in range(-4,36):
            r=bank.routes[max(i,0)%len(bank.routes)]
            j=(17*i)%len(r.x)
            # Recording construction opens the complete log once, as a streaming buffer.
            rec=record(r.r) if arm!="A" else None
            torch.cuda.synchronize();start=time.perf_counter()
            result=engine.restore(r.x[j],rec,(r.r["ids"][j]+.5)/30)
            torch.cuda.synchronize()
            if i>=0:times.append((time.perf_counter()-start)*1000)
            if i>=0 and i<6:
                args,target=bank.batch([(max(i,0)%len(bank.routes),j,0,0)],arm,method(arch))
                with torch.inference_mode():ref=engine.model(*args)[0].mul(255).clamp(0,255).round().byte().permute(1,2,0).cpu().numpy()
                delta=np.abs(ref.astype(int)-result.astype(int))
                assert delta.max()<=1 and delta.mean()<.001,(arm,delta.max(),delta.mean())
        params=sum(p.numel() for p in engine.model.parameters())
        motion_params=sum(p.numel() for p in engine.predictor.model.parameters()) if engine.predictor else 0
        out[arm]=dict(ms_p50=float(np.median(times)),ms_p95=float(np.percentile(times,95)),raw_ms=times,
                      restorer_params=params,predictor_params=motion_params,total=params+motion_params)
    dump(ROOT/"profile.json",out)

def main(split,part):
    inference_config();verify_metrics()
    lock=read(ROOT/"freeze.json")
    assert split in lock["cohorts"]
    folder=ROOT/"scores"/split
    folder.mkdir(exist_ok=True,parents=True)
    bank=Bank(split);attach(bank,split)
    base=("native","on","on",None,False)
    if part=="profile":profiling(bank,lock);return
    if part=="archive":
        torch.backends.cudnn.allow_tf32=True
        old_scores(bank,split,lock,folder);return
    for name in sorted(lock["models"],key=lambda n:(n not in lock["primary"].values(),n)):
        for seed in lock["seeds"]:
            conditions=[base] if part=="native" else []
            if part=="ablate" and name==lock["primary"]["D"]:
                conditions.extend((k,*v,False) for k,v in lock["conditions"].items())
            if part=="ablate" and name in (lock["primary"]["B"],lock["primary"]["C"]):
                conditions.append(("donor_sensors","off","off","donor_sensors",False))
            if part=="ablate" and name in ("trust-D","temporal-D"):
                conditions.append(("stress","on","on","stress",False))
                if name=="trust-D":
                    conditions.extend([("mean_gate","on","on",None,True),("stress_mean_gate","on","on","stress",True)])
            if conditions:
                if part=="ablate":
                    from fixed_conditions import run
                    run(bank,split,lock,name,seed,conditions,folder)
                else:evaluate(bank,split,lock,name,seed,conditions,folder)
if __name__=="__main__":
    main(*sys.argv[1:])

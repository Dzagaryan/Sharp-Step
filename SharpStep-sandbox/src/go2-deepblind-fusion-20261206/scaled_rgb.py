"""Run prefit multipliers on actual quantized RGB endpoints, then clip and requantize the result."""
import argparse
import numpy as np
import torch

from campaign_models import folder, network, predict, source
from convergence_validation import compare
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from screen import configure, SEEDS
from selection import digest
from data import read
from shutter_visibility import rows
from signal_scale import ROOT, SOURCES, RECIPES, CONDITIONS
from study_data import IDENTITY, write_rows


@torch.inference_mode()
def measure(split):
    configure()
    fit={(r["recipe"],r["condition"]):float(r["best_alpha"]) for r in rows(ROOT/"validation.csv")}
    folds={(r["recipe"],r["condition"],r["held_out_family"]):float(r["alpha"]) for r in rows(ROOT/"held-out-families.csv")}
    if split=="historical":
        data=GeometryInputs("validation")
    else:
        data=DevelopmentInputs("development_validation")
        data.hard=data.new_hard
    for name in RECIPES:
        path=ROOT/split/(name+".csv")
        if path.is_file():continue
        weight=folder(name,"full",SEEDS[0])/"best.pt"
        if digest(weight)!=read(SOURCES/name/"manifest.json")["weights"]["full"]:
            raise ValueError("Frozen weights differ from calibration")
        model=network(name,"full",SEEDS[0])
        reference={}
        if split=="historical":
            reference={(r["family"],r["route"],r["frame"],r["condition"]):r for r in rows(SOURCES/name/"interventions-frames.csv")}
        out=[]
        for start in range(0,len(data.hard),2):
            keys=data.hard[start:start+2]
            args,ref=data.batch([(*k,0,0) for k in keys],"full")
            x,xy,p,s,c=args
            if not source(name):p=p[:,0]
            enabled=predict(name,model,(x,xy,p,s,c)).clamp(0,1).mul(255).round()
            truth=ref.mul(255).round()
            def mse(x):return (x-truth).double().square().mean((1,2,3))
            meta=[(data.routes[i].r["family"],data.routes[i].r["key"],str(data.routes[i].r["ids"][j])) for i,j in keys]
            for cond,inputs in (("no_path",(torch.as_tensor(IDENTITY,device=x.device).expand_as(p),s,c)),
                                ("no_commands",(p,s,torch.zeros_like(c))),("no_sensors",(p,torch.zeros_like(s),c))):
                off=predict(name,model,(x,xy,*inputs)).clamp(0,1).mul(255).round()
                alpha=[folds[name,cond,f] if split=="historical" else fit[name,cond] for f,_,_ in meta]
                corrected=off+(enabled-off)*off.new_tensor(alpha)[:,None,None,None]
                values=torch.stack((mse(off),mse(enabled),mse(corrected),mse(corrected.clamp(0,255).round())),1).tolist()
                for key,mult,v in zip(meta,alpha,values,strict=True):
                    if split=="historical":
                        refrow=reference[(*key,cond)]
                        # The phase model's CUDA splat uses atomic sums. A pixel extremely close
                        # to a rounding midpoint can differ by one level between replays.
                        tolerance=511/(384*216*3) if name=="phase__phase" else 2.e-6
                        np.testing.assert_allclose(v[:2],[float(refrow[k]) for k in ("mse_wrong","mse_native")],rtol=0,atol=tolerance)
                        expected=float(refrow["mse_wrong"])-mult*float(refrow["alignment"])+mult**2*float(refrow["output_delta_mse"])
                        np.testing.assert_allclose(v[2],expected,atol=2.e-5+tolerance*(1+2*abs(mult))**2,rtol=0)
                    out.append(dict(family=key[0],route=key[1],frame=key[2],condition=cond,alpha=mult,
                                    mse_off=v[0],mse_on=v[1],mse_float=v[2],mse_adjusted_rgb8=v[3]))
        write_rows(path,out)
        print(split,name,len(out),flush=True)
        del model
    effects=[]
    for name in RECIPES:
        observations=rows(ROOT/split/(name+".csv"))
        for cond in CONDITIONS:
            part=[r for r in observations if r["condition"]==cond]
            def score(k):
                return {(r["family"],r["route"],r["frame"]):float(r[k]) for r in part}
            for a,b in (("mse_off","mse_on"),("mse_off","mse_adjusted_rgb8"),("mse_on","mse_adjusted_rgb8")):
                effects.append(dict(recipe=name,condition=cond,base=a,arm=b,**compare(score(a),score(b))))
    if split=="historical":
        checks=[]
        for name in RECIPES:
            ref={(r["family"],r["route"],r["frame"],r["condition"]):r for r in rows(SOURCES/name/"interventions-frames.csv")}
            for cond in CONDITIONS:
                part=[r for r in rows(ROOT/split/(name+".csv")) if r["condition"]==cond]
                diffs=[]
                for r in part:
                    other=ref[r["family"],r["route"],r["frame"],cond]
                    diffs.append([float(r[k])-float(other[f]) for k,f in (("mse_off","mse_wrong"),("mse_on","mse_native"))])
                differences=np.asarray(diffs)
                if np.abs(differences).mean()>1.e-4:raise ValueError((name,cond,"systematic endpoint drift"))
                checks.append(dict(recipe=name,condition=cond,frames=len(part),max_off_difference=np.abs(differences[:,0]).max(),
                                   max_on_difference=np.abs(differences[:,1]).max(),mean_absolute_difference=np.abs(differences).mean()))
        write_rows(ROOT/"endpoint-replay.csv",checks)
    write_rows(ROOT/split/"gains.csv",effects)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("historical","development","queue"))
    split=p.parse_args().split
    if split=="queue":
        import subprocess,sys,time
        from followup_jobs import wait_for
        def available():
            return int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).splitlines()[0])>=4000
        for split in ("historical","development"):
            while True:
                wait_for(available)
                with (ROOT/(split+".log")).open("a+") as out:
                    pos=out.tell();job=subprocess.run([sys.executable,"-Bu",__file__,split],stdout=out,stderr=subprocess.STDOUT)
                    out.seek(pos);log=out.read()
                if job.returncode==0:break
                if "torch.OutOfMemoryError" not in log:raise RuntimeError(split+" failed")
                time.sleep(45)
        from followup_jobs import publish
        publish()
    else:measure(split)

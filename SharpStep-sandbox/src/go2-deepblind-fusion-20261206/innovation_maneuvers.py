"""Fresh prospective, paired physical Go2 routes with sustained and reversing delivered plans."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import torch
from study_data import HERE,PREVIOUS,write_rows,save_json
from confirmation_data import build
from next_cohort import labels
from independent_checks import main as stream_audit
from command_innovation import ROOT as RULES,SOURCES,features,eligible,disagreement,rows
from data import read
from optical_stream import OpticalStream
from optical_fusion import OpticalFusion
from screen import configure,SEEDS
from selection import digest
from evaluate_study import metrics
import acquisition as ac
import reversal

ROOT=HERE/"innovation-maneuvers"
def design():
    rng=np.random.default_rng(1262607);template=read(PREVIOUS/"design.json")
    used={kind:set() for kind in ("scene","seed")}
    for d in [PREVIOUS,PREVIOUS/"reversal",PREVIOUS.parent/"go2-deblur-multimodal-20261204",
              *[HERE/n for n in ("prospective-1","prospective-2","prospective-3","rare-returns","maneuvers")]]:
        for r in read(d/"routes.json"):
            for kind in used:used[kind].add(r[kind])
    clips=[];roster=[]
    for i,world in enumerate(rng.choice(np.arange(752000000,752999999),16,replace=False)):
        family=f"innovation-{i:03}"
        world=int(world);scene=world+1000000
        if world in used["seed"] or scene in used["scene"]:raise ValueError("Repeated world")
        signed=-1 if i%2 else 1
        yaw=signed*float(rng.uniform(1.25,1.65))
        vx,vy=map(float,rng.uniform([.40,.07],[.82,.26]));vy*=signed
        onset=round(float(rng.uniform(1.36,1.8)),2)
        finish=round(onset+float(rng.uniform(.55,.80)),2)
        lead=round(float(rng.uniform(.04,.10)),2)
        pose=dict(zip(("x","y","yaw"),map(float,rng.uniform([-.25,-.25,-.25],[.25,.25,.25]))))
        for tag,response in (("hold",yaw),("alternate",-yaw)):
            key=family+"-"+tag
            way=[[-2,0,0,0],[.30,0,0,0],[.66,vx,vy,yaw],[2.65,vx,vy,yaw],
                 [2.77,-.42*vx,-vy,-yaw],[3.26,-.42*vx,-vy,-yaw],[3.36,0,0,0],[3.65,0,0,0],
                 [3.80,.55*vx,-vy,-yaw],[4.42,.55*vx,-vy,-yaw],[4.56,0,0,0],[5,0,0,0]]
            c=dict(template["clips"][0],clip_id=key,seed=world,scene_seed=scene,family=family,split="prospective",
                   branch=tag,profile=tag,surface=("wave","uneven","flat")[i%3],initial_pose=pose,command_waypoints=way,
                   packet=dict(plan_id=0,issued_sim_s=round(onset-lead,2),apply_sim_s=onset,end_sim_s=finish,yaw_rad_s=response))
            clips.append(c);roster.append(dict(key=key,cid=key,seed=world,scene=scene,family=family,kind=tag,split="prospective",source="render",
                                               ids=list(range(8,150)),motion=str(ROOT/"physical"/key/"physics/trajectory.npz")))
    spec=dict(template,master_seed=1262607,clips=clips)
    for file,value in ((ROOT/"design.json",spec),(ROOT/"routes.json",roster)):
        if file.exists() and read(file)!=value:raise ValueError("Changed prospective design")
        save_json(file,value)
    return clips,roster

def acquire():
    clips,roster=design()
    ac.HERE=ROOT;ac.__file__=str(Path(__file__).resolve())
    ac.lane((7,clips))
    build(ROOT,roster);labels(ROOT);stream_audit(ROOT.name)

def classify(stream,cohort):
    lab={(r["route"],int(r["frame"])):bool(int(r["strong"])) for r in rows(HERE/"groups"/(cohort+".csv"))}
    doc=read(RULES/"definition.json")
    if digest(RULES/"coefficients.npz")!=doc["weights"] or digest(HERE/"command_innovation.py")!=doc["source"]:raise ValueError("Changed definition")
    source=HERE/cohort;result=[]
    with np.load(RULES/"coefficients.npz") as coef:
        for i,route in enumerate(stream.routes):
            key=route.r["key"]
            if route.r["family"] in doc["families"]:raise ValueError(key)
            with np.load(source/"coldstart"/(key+".npz")) as e,np.load(source/"dataset"/key/"features.npz") as f:
                c=np.concatenate((e["c"][:,0],f["c"][:,0]))
            x=features(stream.sensors[i],stream.paths[i]);flags={}
            for name,(field,_,_) in SOURCES.items():
                model={k:coef[name+"_"+k] for k in ("mx","sx","coef","bias","scale")}
                residual=disagreement(x,c[:,field],model)
                flags[name]=(eligible(c,name),residual>=doc["thresholds"][name]["q90"],residual)
            for j in range(len(c)):
                r=dict(i=i,route=key,family=route.r["family"],frame=j,strong=int(lab[key,j]))
                for name,(ok,rare,val) in flags.items():
                    r[name+"_eligible"]=int(r["strong"] and ok[j])
                    r[name+"_selected"]=int(r[name+"_eligible"] and rare[j])
                    r[name+"_rms"]=val[j] if r[name+"_eligible"] else ""
                result.append(r)
    return result

def verify():
    configure()
    from prospective import Stream
    pop=classify(Stream("prospective-1"),"prospective-1")
    known={(r["route"],int(r["frame"])):r for r in rows(RULES/"prospective-1-frames.csv")}
    if len(known)!=len(pop):raise RuntimeError("Cohort coverage")
    for r in pop:
        ref=known[r["route"],r["frame"]]
        for s in SOURCES:
            for k in ("_eligible","_selected"):
                if int(ref[s+k])!=r[s+k]:raise RuntimeError("Mismatch in selected frames")
            if r[s+"_eligible"]:np.testing.assert_allclose(r[s+"_rms"],float(ref[s+"_rms"]),rtol=1e-6,atol=1e-7)
    save_json(ROOT/"selector-audit.json",dict(frames=len(pop),matches=sum(r["strong"] for r in pop),sources=list(SOURCES),
        reference=digest(RULES/"prospective-1-frames.csv"),thresholds=digest(RULES/"definition.json")))

@torch.inference_mode()
def score():
    configure();lock=read(HERE/"round2/freeze.json");arch=lock["selected"]["full"]
    for k,h in lock["sources"].items():
        if digest(HERE/k)!=h:raise RuntimeError(k)
    stream=OpticalStream(ROOT.name);pop=classify(stream,ROOT.name)
    write_rows(ROOT/"eligibility.csv",pop);stats=[]
    selected=[r for r in pop if any(r[s+"_selected"] for s in SOURCES)]
    for seed in SEEDS:
        for arm in ("path_sensors","full"):
            path=HERE/"round2/fits"/f"{arch}-{arm}-{seed}"/"best.pt"
            if digest(path)!=lock["files"][str(path.relative_to(HERE))]:raise RuntimeError(path)
            net=OpticalFusion(arch).cuda().eval()
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            for mode in (["native"] if arm=="path_sensors" else ["native",*[v[2] for v in SOURCES.values()]]):
                entries=selected if mode=="native" else [r for r in selected if any(v[2]==mode and r[k+"_selected"] for k,v in SOURCES.items())]
                dest=ROOT/"scoring"/f"{arch}-{arm}-{seed}-{mode}.csv"
                if not entries:continue
                if dest.exists():continue
                out=[]
                for pos in range(0,len(entries),4):
                    sub=entries[pos:pos+4]
                    a,ref=stream.numbered_batch([(r["i"],r["frame"]) for r in sub],arm,mode,True)
                    mse,psnr,ssim=metrics(net(*a),ref,True)
                    for r,m,p,s in zip(sub,mse,psnr,ssim):
                        out.append(dict(route=r["route"],family=r["family"],frame=r["frame"],mse=m,psnr=p,ssim=s))
                write_rows(dest,out)
    for s,(_,_,omit) in SOURCES.items():
        subset={(r["route"],r["frame"]):r["family"] for r in selected if r[s+"_selected"]}
        fam=sorted(set(subset.values()));n=len(fam)
        for ref_arm,ref_mode,tag in (("path_sensors","native","all_direct_commands"),("full",omit,"this_direct_source")):
            values=[]
            for arm,cond in (("full","native"),(ref_arm,ref_mode)):
                seeds=[]
                for seed in SEEDS:
                    if not n:continue
                    rec=rows(ROOT/"scoring"/f"{arch}-{arm}-{seed}-{cond}.csv")
                    idx={(r["route"],int(r["frame"])):r for r in rec}
                    if len(idx)!=len(rec):raise ValueError("Duplicate scores")
                    by=defaultdict(list)
                    for k,f in subset.items():
                        if idx[k]["family"]!=f:raise ValueError(k)
                        by[f].append(float(idx[k]["mse"]))
                    seeds.append([np.mean(by[f]) for f in fam])
                if n:values.append(np.mean(seeds,axis=0))
            old=cur=gain=low=high=blo=bhi=""
            if n:
                a,b=values;old=b.mean();cur=a.mean();gain=100*(1-cur/old)
                if n>1:
                    draw=np.random.default_rng(126206).integers(n,size=(20000,n));d=100*(1-a[draw].mean(1)/b[draw].mean(1))
                    low,high,blo,bhi=np.quantile(d,[.025,.975,.025/3,1-.025/3])
            stats.append(dict(cohort=ROOT.name,source=s,architecture=arch,contrast=tag,new_arm="full",base_arm=ref_arm,base_condition=ref_mode,
                              eligible_strong=sum(r[s+"_eligible"] for r in pop),frames=len(subset),routes=len({k[0] for k in subset}),families=n,
                              mse_ref=old,mse_new=cur,gain=gain,low=low,high=high,bonf_low=blo,bonf_high=bhi))
    write_rows(ROOT/"source-gains.csv",stats)

if __name__=="__main__":
    if sys.argv[1]=="one":
        dest=Path(sys.argv[3]);reversal.DEST=dest.parents[1]
        try:reversal.continuous_capture(sys.argv[2],dest)
        except BaseException:traceback.print_exc();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    actions={"design":design,"acquire":acquire,"verify":verify,"score":score}
    p=argparse.ArgumentParser();p.add_argument("phase",choices=actions)
    actions[p.parse_args().phase]()

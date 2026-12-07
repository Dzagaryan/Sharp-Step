"""Measure locked third-campaign systems on every frame of the third independent cohort."""
import argparse
import csv
import json
import time
import numpy as np
import torch
from study_data import HERE, ARMS, save_json, write_rows
from screen import configure, SEEDS
from selection import digest
from campaign_models import ROOT, folder, network, predict, source
from confirm import MODES, picture
from optical_stream import OpticalStream
from evaluate_study import metrics
from confirm_stats import main as summarize

@torch.inference_mode()
def run(phase):
    configure()
    cohort="prospective-3";root=ROOT/cohort
    label=HERE/"groups"/(cohort+".csv")
    lock_path=ROOT/"freeze.json"
    lock=json.loads(lock_path.read_text())
    for name,value in lock["sources"].items():
        if digest(HERE/name)!=value:raise ValueError(f"Frozen file changed: {name}")
    if phase=="summarize":
        summarize(root,label,lock_path)
        from additional_signal_effects import run as additional_effects
        additional_effects(root,lock)
        return
    stream=OpticalStream(cohort)
    with label.open() as f:labels={(r["route"],int(r["frame"])):r for r in csv.DictReader(f)}
    keys={(r.r["key"],j) for r in stream.routes for j in r.r["ids"]}
    if keys!=set(labels):raise ValueError("Mismatched frames or duplicate routes")
    examples={}
    for i in [0,len(stream.routes)//3,2*len(stream.routes)//3]:
        name=stream.routes[i].r["key"]
        j=max(stream.routes[i].r["ids"],key=lambda j:float(labels[name,j]["length_px"]))
        examples[i,j]=name+"-"+str(j)
    images=root/"examples";images.mkdir(parents=True,exist_ok=True)
    elected=sorted({lock["selected"]["full"],lock["selected"]["balanced"]})
    combinations={(n,t) for n in elected for t in ARMS}|{(lock["baseline_rgb"],"rgb"),(lock["previous_winner"],"full")}
    combinations.update((n,arm) for n in lock["additional_all_arms"] for arm in ARMS)
    combinations.update((n,"full_command_path") for n in elected)
    for name,arm in sorted(combinations):
        modes=MODES if arm=="full" and name in elected else ("native",)
        arm_inputs="full" if arm=="full_command_path" else arm
        for seed in SEEDS:
            group=root/f"{name}-{arm}-{seed}";group.mkdir(exist_ok=True)
            todo=[m for m in modes if (phase=="native")== (m=="native") and not (group/(m+".csv")).exists()]
            if not todo:continue
            path=folder(name,arm,seed)/"best.pt"
            if digest(path)!=lock["files"][str(path)]:raise ValueError(path)
            net=network(name,arm,seed)
            mode_for=lambda m:"commands_in_predictor" if arm=="full_command_path" else m
            profile=group/"profile.json"
            if not profile.exists():
                a,_=stream.numbered_batch([stream.keys[120]],arm_inputs,mode_for("native"),source(name))
                for _ in range(5):predict(name,net,a)
                torch.cuda.synchronize();ms=[]
                for _ in range(30):
                    start=time.perf_counter();predict(name,net,a);torch.cuda.synchronize()
                    ms.append(1000*(time.perf_counter()-start))
                save_json(profile,dict(ms=float(np.median(ms)),parameters=sum(p.numel() for p in net.parameters()),
                          definition="CUDA batch 1, all output pixels, includes tiling if selected; cached causal inputs"))
            for mode in todo:
                rows=[];chunk=2 if not name.startswith("tile__") else 1
                for pos in range(0,len(stream.keys),chunk):
                    ids=stream.keys[pos:pos+chunk]
                    args,ref=stream.numbered_batch(ids,arm_inputs,mode_for(mode),source(name))
                    output=predict(name,net,args)
                    mse,psnr,ssim=metrics(output,ref,mode=="native")
                    for b,(i,j) in enumerate(ids):
                        route=stream.routes[i].r
                        rows.append(dict(route=route["key"],family=route["family"],frame=j,mse=mse[b],psnr=psnr[b],ssim=ssim[b]))
                        if (i,j) in examples and seed==SEEDS[0] and mode=="native":
                            for tag,img in (("input",args[0][b]),("sharp",ref[b]),(name+"-"+arm,output[b])):
                                save=images/(examples[i,j]+"--"+tag+".png")
                                if not save.exists():picture(img).save(save)
                if {(r["route"],r["frame"]) for r in rows}!=keys or len(rows)!=len(keys):raise ValueError("Frame coverage")
                write_rows(group/(mode+".csv"),rows);print(name,arm,seed,mode,len(rows),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("native","interventions","summarize"));run(p.parse_args().phase)

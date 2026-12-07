"""Fresh primary and complementary manoeuvre tests after freezing all second-round choices."""
import argparse
import collections
import json
import time
import numpy as np
import torch
from study_data import HERE, ARMS, save_json, write_rows
from data import read
from screen import configure, SEEDS
from selection import digest
from optical_fusion import NAMES2,OpticalFusion
from optical_stream import OpticalStream
from campaign_models import folder as recipe_folder, source as optical_input, network as recipe_network, predict as recipe_predict
from fusion import Fusion
from confirm import MODES,forward,picture,load_net
from confirm_stats import main as summarize
from evaluate_study import metrics

@torch.inference_mode()
def run(cohort,phase):
    configure();root=HERE/"round2"
    lock=read(root/"freeze.json")
    for path,sha in lock["sources"].items():
        if digest(HERE/path)!=sha:raise ValueError(f"Changed frozen artifact {path}")
    extra=cohort=="maneuvers";role="targeted" if extra else None
    local=root/cohort
    label=HERE/"groups"/("maneuvers-targeted.csv" if extra else cohort+".csv")
    if phase=="summarize":
        summarize(local,label,root/"freeze.json")
        return
    stream=OpticalStream(cohort,role)
    keys={(r.r["key"],j) for r in stream.routes for j in range(150)}
    import csv
    labs={(r["route"],int(r["frame"])):r for r in csv.DictReader(label.open())}
    assert set(labs)==keys
    elected=set([lock["selected"]["full"],lock["selected"]["balanced"]])
    combos={(arch,t) for arch in elected for t in ARMS}
    combos.update(((lock["baseline_rgb"],"rgb"),(lock["previous_winner"],"full")))
    combos.add((lock["within_budget_rgb"],"rgb"))
    combos.update((a,"full_command_path") for a in elected)
    images=local/"examples";images.mkdir(parents=True,exist_ok=True)
    examples={}
    for i in [0,len(stream.routes)//3,2*len(stream.routes)//3]:
        name=stream.routes[i].r["key"]
        j=max(range(150),key=lambda j:float(labs[name,j]["length_px"]))
        examples[i,j]=name+"-"+str(j)
    for arch,arm in sorted(combos):
        composite="__" in arch
        extended=optical_input(arch) if composite else arch in NAMES2
        evaluate=recipe_predict if composite else forward
        size=1 if arch.startswith("tile__") else 6
        for seed in SEEDS:
            group=local/f"{arch}-{arm}-{seed}";group.mkdir(parents=True,exist_ok=True)
            basename=HERE/("round2" if extended else "")/"fits"/f"{arch}-{arm}-{seed}"/"best.pt"
            if composite:basename=recipe_folder(arch,arm,seed)/"best.pt"
            if arm=="full_command_path":basename=root/"command-path"/"fits"/f"{arch}-full-{seed}"/"best.pt"
            data_arm="full" if arm=="full_command_path" else arm
            todo=[m for m in (MODES if arch in elected and arm=="full" else ("native",))
                 if not (group/(m+".csv")).exists() and (phase=="all" or (phase=="native")==(m=="native"))]
            if not todo:continue
            if arch.startswith("archived-"):
                net=load_net(arch,arm,seed,read(HERE/"freeze.json"))
            else:
                key=str(basename.relative_to(HERE)) if basename.is_relative_to(HERE) else str(basename)
                if digest(basename)!=lock["files"][key]:raise ValueError(basename)
                if composite:net=recipe_network(arch,arm,seed)
                else:
                    net=(OpticalFusion if extended else Fusion)(arch).cuda().eval()
                    net.load_state_dict(torch.load(basename,weights_only=True,map_location="cpu"))
            profile=group/"profile.json"
            if not profile.exists():
                a,_=stream.numbered_batch([stream.keys[120]],data_arm,"commands_in_predictor" if arm=="full_command_path" else "native",extended)
                for _ in range(5):evaluate(arch,net,a)
                torch.cuda.synchronize();ms=[]
                for _ in range(30):
                    start=time.perf_counter();evaluate(arch,net,a);torch.cuda.synchronize();ms.append(1000*(time.perf_counter()-start))
                save_json(profile,dict(ms=float(np.median(ms)),parameters=sum(p.numel() for p in net.parameters()),definition="CUDA forward with precomputed geometry, full frame, batch 1"))
            buffer={m:[] for m in todo}
            for start in range(0,len(stream.keys),size):
                ids=stream.keys[start:start+size]
                base=None
                for m in todo:
                    a,ref=stream.numbered_batch(ids,data_arm,"commands_in_predictor" if arm=="full_command_path" else m,extended)
                    if extended and len(todo)>1:
                        if base is None:base=net.base(a[0])
                        out=net(*a,base_rgb=base)
                        if start==0:torch.testing.assert_close(out,net(*a),atol=0,rtol=0)
                    else:out=evaluate(arch,net,a)
                    mse,psnr,ssim=metrics(out,ref,m=="native")
                    for b,(i,j) in enumerate(ids):
                        name=stream.routes[i].r["key"];fam=stream.routes[i].r["family"]
                        buffer[m].append(dict(route=name,family=fam,frame=j,mse=mse[b],psnr=psnr[b],ssim=ssim[b]))
                        if (i,j) in examples and m=="native" and seed==SEEDS[0]:
                            for tag,image in (("input",a[0][b]),("sharp",ref[b]),(arch+"-"+arm,out[b])):
                                path=images/(examples[i,j]+"--"+tag+".png")
                                if not path.exists():picture(image).save(path)
            for m,rows in buffer.items():
                write_rows(group/(m+".csv"),rows);print(cohort,arch,arm,seed,m,len(rows),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cohort",choices=("prospective-2","maneuvers"));p.add_argument("phase",choices=("all","native","interventions","summarize"))
    args=p.parse_args();run(args.cohort,args.phase)

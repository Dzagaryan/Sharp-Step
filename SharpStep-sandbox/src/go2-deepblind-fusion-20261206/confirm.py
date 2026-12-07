"""Score frozen systems on every new frame, and test direct inputs on fixed weights."""
import csv
import json
import statistics
import time
import numpy as np
import torch
from PIL import Image
from study_data import HERE, PREVIOUS, ARMS, save_json, write_rows
from fusion import Fusion
from prospective import Stream
from selection import digest
from evaluate_study import metrics
from screen import configure, SEEDS

MODES=("native","donor_path","donor_command","late_plan","no_commands","no_sensors","no_trajectory","commands_in_predictor","no_body","no_joint_targets","no_plan")
def load_net(arch,arm,seed,lock):
    if arch.startswith("archived-"):
        from fit_study import build_model
        from architecture_control import OldRGB
        name=arch.removeprefix("archived-")
        net=OldRGB() if name=="oldrgb" else build_model(name)
        archive_seed=(642501,642502,642503)[SEEDS.index(seed)]
        p=PREVIOUS/"fits"/f"{name}-A-{archive_seed}"/"best.pt"; key=str(p)
    else:
        net=Fusion(arch)
        p=(HERE/"command-path"/"fits"/f"{arch}-full-{seed}"/"best.pt" if arm=="full_command_path" else HERE/"fits"/f"{arch}-{arm}-{seed}"/"best.pt");key=str(p.relative_to(HERE))
    if digest(p)!=lock["files"][key]:raise ValueError(f"Changed checkpoint {p}")
    net.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
    return net.cuda().eval()
def forward(arch,net,args):
    if arch.startswith("archived-"):
        img,xy,p,s,c=args
        if arch=="archived-inverse":p=p[:,None].expand(-1,3,-1,-1,-1)
        return net(img,xy,p,s,c,torch.zeros_like(c[:,:,:12]))
    return net(*args)
def picture(t):
    return Image.fromarray(t.mul(255).clamp(0,255).round().to(torch.uint8).cpu().permute(1,2,0).numpy())
def shared_input(net,img):
    layers=net.base.layers
    x=img;skips=[]
    for start in range(0,10,2):
        x=layers[start+1](layers[start](x).relu()).relu()
        if start<8:skips.append(x);x=torch.nn.functional.max_pool2d(x,2)
    for start,skip in zip((10,13,16),reversed(skips[1:])):
        x=layers[start](x)
        x=torch.nn.functional.pad(x,(0,skip.shape[-1]-x.shape[-1],0,skip.shape[-2]-x.shape[-2]))
        x=layers[start+2](layers[start+1](torch.cat((x,skip),1)).relu()).relu()
    return x,skips[0]

def conditioned(net,cached,args):
    img,xy,p,s,c=args
    x,skip=cached
    x=net.fuse(x,p,xy,s,c,img.shape[-2:])
    layers=net.base.layers
    x=layers[19](x)
    x=torch.nn.functional.pad(x,(0,skip.shape[-1]-x.shape[-1],0,skip.shape[-2]-x.shape[-2]))
    x=layers[21](layers[20](torch.cat((x,skip),1)).relu()).relu()
    return layers[-1](x)

@torch.inference_mode()
def run(phase="all"):
    configure()
    lock=json.loads((HERE/"freeze.json").read_text())
    for name,value in lock["source_hash"].items():
        if digest(HERE/name)!=value:raise ValueError(f"Changed frozen input {name}")
    stream=Stream()
    groups={(r["route"],int(r["frame"])):r for r in csv.DictReader((HERE/"groups/prospective-1.csv").open())}
    assert len(groups)==len(stream.keys)
    examples={}
    for i in [0,len(stream.routes)//3,2*len(stream.routes)//3]:
        route=stream.routes[i].r["key"]
        j=max(range(150),key=lambda j:float(groups[route,j]["length_px"]))
        examples[i,j]=route+"-"+str(j)
    dest=HERE/"confirmation"
    images=dest/"examples";images.mkdir(parents=True,exist_ok=True)
    elected=set([lock["selected"]["full"],lock["selected"]["balanced"]])
    combos={(arch,t) for arch in elected for t in ARMS}
    combos.add((lock["baseline_rgb"],"rgb"))
    combos.update((a,"full_command_path") for a in elected)
    for arch,arm in sorted(combos):
        for seed in SEEDS:
            modes=MODES if arch in elected and arm=="full" else ("native",)
            net=load_net(arch,arm,seed,lock)
            group=dest/f"{arch}-{arm}-{seed}";group.mkdir(parents=True,exist_ok=True)
            profile=group/"profile.json"
            if not profile.exists():
                args,_=stream.altered_batch([stream.keys[120]],"full" if arm=="full_command_path" else arm,"commands_in_predictor" if arm=="full_command_path" else "native")
                for _ in range(5):forward(arch,net,args)
                torch.cuda.synchronize()
                elapsed=[]
                for _ in range(30):
                    start=time.perf_counter();forward(arch,net,args);torch.cuda.synchronize()
                    elapsed.append(1000*(time.perf_counter()-start))
                save_json(profile,dict(ms=float(np.median(elapsed)),definition="CUDA DeepBlind + adapter, batch 1, full frame, cached causal inputs; excludes trajectory predictor",
                                      parameters=sum(p.numel() for p in net.parameters())))
            todo=[m for m in modes if not (group/(m+".csv")).exists() and
                  (phase=="all" or (phase=="native")== (m=="native"))]
            if not todo:continue
            buffer={m:[] for m in todo}
            for start in range(0,len(stream.keys),6):
                ids=stream.keys[start:start+6]
                shared=None
                for mode in todo:
                    args,ref=stream.altered_batch(ids,"full" if arm=="full_command_path" else arm,"commands_in_predictor" if arm=="full_command_path" else mode)
                    if len(todo)>1 and not arch.startswith("archived-"):
                        if shared is None:shared=shared_input(net,args[0])
                        out=conditioned(net,shared,args)
                        if start==0:torch.testing.assert_close(out,net(*args),rtol=0,atol=0)
                    else:out=forward(arch,net,args)
                    mse,psnr,ssim=metrics(out,ref,mode=="native")
                    for b,(i,j) in enumerate(ids):
                        name=stream.routes[i].r["key"]
                        buffer[mode].append(dict(route=name,family=stream.routes[i].r["family"],frame=j,mse=mse[b],psnr=psnr[b],ssim=ssim[b]))
                        if (i,j) in examples and mode=="native" and seed==SEEDS[0]:
                            prefix=examples[i,j]
                            for tag,image in (("input",args[0][b]),("sharp",ref[b]),(arch+"-"+arm,out[b])):
                                target=images/(prefix+"--"+tag+".png")
                                if not target.exists():picture(image).save(target)
            for mode,rows in buffer.items():
                write_rows(group/(mode+".csv"),rows);print(arch,arm,seed,mode,len(rows),flush=True)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("phase",choices=("all","native","interventions"),nargs="?",default="all")
    run(parser.parse_args().phase)

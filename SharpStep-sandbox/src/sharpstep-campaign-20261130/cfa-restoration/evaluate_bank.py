from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import importlib.util
import json
import os
import sys
import time
import numpy as np
import torch
from cfa import HERE,BASE,LEVELS,SITES,primary,filter_planes,mhc,mosaic,to8,stream
from fast import FastRestore
sys.path.insert(0,str(BASE/"temporal-network"))
from inputs import previous,build
sys.path.insert(0,str(BASE/"variance-bm3d"))
from operator_bm3d import apply as bm3d
def five_runtime():
    sys.path.insert(0,str(BASE/"five-frame-benchmark"))
    s=importlib.util.spec_from_file_location('compare_five_rgb',BASE/"five-frame-benchmark/score.py")
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@torch.inference_mode()
def output(net,features,l,ms,mode):
    x=torch.from_numpy(features).permute(0,3,1,2).float()
    x=torch.cat((x,torch.full_like(x[:,:2],128.)),1).contiguous(memory_format=torch.channels_last)
    m=x.new_tensor([l,ms]).expand(len(x),2)
    a=torch.cat([net(v,w,mode) for v,w in zip(x.split(3),m.split(3))])
    return a.mul(255).round().clamp(0,255).byte().permute(0,2,3,1).contiguous().numpy()
def plane_bm(raw,l,ms,amount):
    small=np.concatenate([raw[:,y::2,x::2] for y,x,c in SITES])
    color=np.repeat(small[...,None],3,axis=-1)
    result=bm3d(color,l,ms,amount)[...,0]
    restored=np.empty_like(raw)
    for (y,x,c),arr in zip(SITES,np.split(result,4)):
        restored[:,y::2,x::2]=arr
    return np.stack([to8(mhc(a)) for a in restored])
def photo_metrics(images,sharp):
    q=np.asarray(images,dtype="f4");s=sharp.astype("f4")
    diff=q-s;luma=cv2.cvtColor(s[0],cv2.COLOR_RGB2GRAY)
    dx=cv2.Sobel(luma,cv2.CV_32F,1,0);dy=cv2.Sobel(luma,cv2.CV_32F,0,1)
    edge=dx*dx+dy*dy;edge=edge>=np.quantile(edge,.75)
    c=np.stack((diff[...,0]-diff[...,1],diff[...,2]-diff[...,1]),axis=-1)
    return dict(rgb=previous.metric(images,sharp),chroma_rmse=float(np.sqrt((c*c).mean())),
        first_frame_edge_rmse=float(np.sqrt((diff[0][edge]**2).mean())))
def make_jobs(stage):
    root=BASE/("causal-frame-fusion/independent" if stage=="val" else "fast-confirm")
    specs=json.loads((root/"design.json").read_text())["clips"]
    if stage=="val":
        specs=specs[30:]
    return [(v["clip_id"],start,root/"images"/v["clip_id"]/f"{start}.npz") for v in specs for start in json.loads((root/"images"/v["clip_id"]/"complete.json").read_text())["windows"]]
def lane(job):
    stage,kind,jobs,cores=job
    os.sched_setaffinity(0,set(cores));cv2.setNumThreads(1);torch.set_num_threads(len(cores))
    nets={};bm=json.loads((BASE/"variance-bm3d/selection.json").read_text())
    if kind=="small":
        for tag in ("prior","plain","cfa","spatial"):
            path=BASE/"fast-restoration/weights/841135/video.pt" if tag=="prior" else HERE/"weights"/tag/"step-4000.pt"
            while not path.is_file():
                time.sleep(1)
            model=FastRestore().eval().to(memory_format=torch.channels_last)
            model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"));nets[tag]=model
    if kind=="five":
        run=five_runtime()
        while not (HERE/"weights/five/complete.json").exists():
            time.sleep(1)
        deep=run.FiveFrames(False).eval().to(memory_format=torch.channels_last)
        deep.load_state_dict(torch.load(HERE/"weights/five/step-4000.pt",weights_only=True,map_location="cpu"))
    for key,start,path in jobs:
        dest=HERE/"scores"/stage/kind/key/f"{start}.json"
        if dest.exists():
            continue
        groups={}
        with np.load(path) as a:
            sharp=a["sharp"][-12:];n=int(a["n_all"]);gt=a["truth"]
            for l,ms in LEVELS:
                raw=np.stack([mosaic(v) for v in a[f"raw_{l}_{ms}"][-12:]])
                if kind=="five":
                    base=np.stack([cv2.cvtColor(v,cv2.COLOR_BayerRGGB2RGB) for v in raw])
                    outputs=dict(five=run.predict(deep,base,l,ms,False))
                elif kind=="bm":
                    amount=float(bm[str(l)]["by_shutter"][str(ms)].split("/")[1])
                    mb=plane_bm(raw,l,ms,amount);post=bm3d(np.stack([cv2.cvtColor(v,cv2.COLOR_BayerRGGB2RGB) for v in raw]),l,ms,amount)
                    outputs=dict(plane_bm=mb,post_bm=post)
                    for tag,v in tuple(outputs.items()):
                        outputs[tag+"_four"]=np.stack(build(v,l*ms/8)["four"])
                else:
                    plain,aware=stream(raw,l,ms)
                    if kind=="classical":
                        bil,photo=plain[...,:3].copy(),plain[...,3:6].copy()
                        corrected,de=aware[...,:3].copy(),aware[...,3:6].copy()
                        edge=np.stack([cv2.cvtColor(q,cv2.COLOR_BayerRGGB2RGB_EA) for q in raw])
                        outputs=dict(bilinear=bil,edge_aware=edge,mhc=corrected,photon_post=photo,plane_photon=de,
                            recursive_post=plain[...,6:9].copy(),recursive_planes=aware[...,6:9].copy())
                        for tag,v in (("post",photo),("planes",de)):
                            temporal=build(v,l*ms/8)
                            outputs["four_"+tag]=np.stack(temporal["four"])
                            outputs["detail_"+tag]=np.stack([previous.restore_color(q) for q in temporal["four_detail"]])
                    else:
                        outputs={tag:output(net,plain if tag in ("prior","plain") else aware,l,ms,"rgb" if tag=="spatial" else "video") for tag,net in nets.items()}
                out={}
                for tag,rgb in outputs.items():
                    val=photo_metrics(rgb,sharp)
                    val["tracks"]=previous.measure_trajectories([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in rgb],gt,n)
                    out[tag]=val
                groups[l]=out
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(f".{os.getpid()}.tmp");tmp.write_text(json.dumps(dict(route=key,start=start,anchors=n,results=groups),allow_nan=False)+"\n");tmp.replace(dest)
        print(stage,kind,key,start,flush=True)
if __name__=="__main__":
    stage,kind=sys.argv[1:];rows=make_jobs(stage)
    if stage=="test" and kind=="bm":
        rows=[r for r in rows if int(r[0])<=30]
    if kind=="five":
        cores=((4,6),(8,10),(12,14))
    else:
        cores=((16,),(18,),(20,),(22,)) if kind=="classical" else ((24,),(25,),(26,),(27,))
    with ProcessPoolExecutor(len(cores)) as pool:
        list(pool.map(lane,[(stage,kind,rows[i::len(cores)],c) for i,c in enumerate(cores)]))

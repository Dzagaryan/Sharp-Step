"""Frame-level exports, family-balanced estimates and route-clustered paired intervals."""
import csv
from pathlib import Path
import numpy as np
from data import HERE,read,dump
from score_pipeline import variants

OUT=HERE/"results"
def write(name,rows):
    with (OUT/name).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def state():
    select=read(HERE/"selection.json")
    route=[r for r in read(HERE/"routes.json") if r["split"]=="test"]
    index=[(r["key"],i) for r in route for i in r["ids"]]
    groups=np.array([r["family"] for r in route for _ in r["ids"]])
    kinds=np.array([r["kind"] for r in route for _ in r["ids"]])
    methods={}
    files={lab:HERE/"scores"/(lab+".json") for lab,*_ in variants(select)}
    files["raw"]=HERE/"scores/raw.json"
    files.update({"author-"+k:HERE/f"authors-test-amended-{k}.json" for k in ("blind","naf","gyro")})
    files.update({k:HERE/f"archive-test-{k}.json" for k in ("original-cal","exact-6119","exact-6120","mixed-6119","mixed-6120")})
    for k,path in files.items():
        rec=read(path)["records"];lookup={(r["key"],r["frame"]):r for r in rec}
        assert len(set(index))==len(index)==len(lookup)==len(rec) and set(lookup)==set(index),k
        methods[k]=[lookup[i] for i in index]
    return select,route,index,groups,kinds,methods

def family_matrix(methods,groups,mask):
    return {k:np.array([[np.mean([r[m] for r,g,s in zip(rows,groups,mask) if s and g==family]) for m in ("mse","psnr","ssim")]
                         for family in sorted(set(groups))]) for k,rows in methods.items()}

SEL=("mse","psnr","ssim")
def contrast(name,a,b,trial):
    diff=a-b
    change=100*(1-a[:,0].mean()/b[:,0].mean())
    boot=100*(1-a[trial,0].mean(1)/b[trial,0].mean(1))
    v=dict(comparison=name,mse_gain_pct=change,gain_lo=np.quantile(boot,.025),gain_hi=np.quantile(boot,.975),
           families_better=int(sum(diff[:,0]<0)),families=len(diff))
    avg=diff[trial].mean(1)
    for j,k in enumerate(SEL):
        v.update({k+"_delta":diff[:,j].mean(),k+"_lo":np.quantile(avg[:,j],.025),k+"_hi":np.quantile(avg[:,j],.975)})
    return v

def training_counts(key,candidate):
    path=HERE/"weights"/key;phase=candidate["phase"];meta=read(path/(phase+".json"))
    rows=[r for r in read(HERE/"routes.json") if r["split"]=="train"]
    if key.startswith("wiener"):
        seen=set(map(tuple,meta["seen_frame_indices"]));steps=meta["step"]
    else:
        hist=read(path/"history.json");seen=set();steps=0
        stages=["adapter","full"] if phase=="full" and "adapter" in candidate["phases"] else [phase]
        for stage in stages:
            best=min((e for e in hist if e["phase"]==stage),key=lambda e:e["quick_mse"])
            n=best["step"];steps+=n
            rng=np.random.default_rng(641204+int(stage=="full" and "adapter" in candidate["phases"]))
            for _ in range(n*4):
                route=rows[int(rng.integers(len(rows)))];i=route["ids"][int(rng.integers(len(route["ids"])))]
                seen.add((route["key"],i))
                rng.integers(0,(384-96)//2+1);rng.integers(0,(216-96)//2+1)
    return dict(params=candidate["parameters"],trainable=meta["trainable"],phase=phase,steps=steps,
                train_routes=len({r for r,i in seen}),train_frames=len(seen),available_train_routes=len(rows),
                available_train_frames=sum(len(r["ids"]) for r in rows),
                step_ms=meta["step_ms_p50"],train_vram_mib=meta["peak_cuda_alloc_mib"])

def summarize():
    OUT.mkdir(exist_ok=True)
    s,route,index,groups,kinds,methods=state()
    frames=[dict(method=k,key=r["key"],family=r["family"],kind=r["kind"],frame=r["frame"],
                 mse=r["mse"],psnr=r["psnr"],ssim=r["ssim"],ms=r.get("ms",""),gpu_mib=r.get("vram_mib",""))
            for k,rows in methods.items() for r in rows]
    write("frames.csv",frames)
    pairs=[]
    for f in ("blind","gyro","naf"):
        for j,k,n in [(2,1,"trajectory"),(3,2,"sensors"),(4,3,"command")]:
            pairs.append((f+"-"+n,f"{f}-a{j}-w16",f"{f}-a{k}-w16"))
    for m in ("blind-a4-w16","gyro-a4-w16","naf-a4-w16","SharpStep"):
        both=m;off=m+"-P0D0";p=m+"-P1D0";d=m+"-P0D1"
        for label,a,b in [("P|D0",p,off),("P|D1",both,d),("D|P0",d,off),("D|P1",both,p),("PD",both,off)]:
            pairs.append((m+"-"+label,a,b))
    pairs.extend([("end-command","EndToEnd","EndToEnd-noC"),("end-other","EndToEnd-other","EndToEnd"),
                  ("own-v-author","SharpStep","author-"+s["best_author"]),("own-v-tuned","SharpStep",s["best_finetuned"]),
                  ("tuned-v-author",s["best_finetuned"],"author-"+s["best_author"]),("own-v-original","SharpStep","original-cal"),
                  ("oracle-v-est","SharpStep-truth","SharpStep"),("newC-v-oldC","SharpStep","SharpStep-oldC"),
                  ("newS-v-oldS","SharpStep-P0D1","SharpStep-oldS"),("newC-v-gyro","SharpStep","SharpStep-gyro")])
    for seed in (6119,6120):pairs.append((f"old-mixed-exact-{seed}",f"mixed-{seed}",f"exact-{seed}"))
    for a in s["main"]:pairs.append((a+"-vs-bestRGB",a,s["best_rgb"]))
    rng=np.random.default_rng(641206);n=len(set(groups));trial=rng.integers(n,size=(20000,n))
    summ=[];comparisons=[]
    for section in ("all","ordinary","turn"):
        mask=np.ones(len(index),bool) if section=="all" else kinds==section
        mat=family_matrix(methods,groups,mask)
        for k,m in mat.items():
            est=m.mean(0);bs=m[trial].mean(1);v=dict(section=section,method=k,frames=int(mask.sum()),families=n)
            for j,label in enumerate(SEL):v.update({label:est[j],label+"_lo":np.quantile(bs[:,j],.025),label+"_hi":np.quantile(bs[:,j],.975)})
            v["pooled_psnr"]=10*np.log10(255**2/est[0]);summ.append(v)
        for label,a,b in pairs:comparisons.append(dict(section=section,model=a,reference=b,**contrast(label,mat[a],mat[b],trial)))
    write("scores.csv",summ);write("contrasts.csv",comparisons)
    details=[]
    for label,key in s["main"].items():
        candidate=s["candidates"][key];rows=methods[label]
        details.append(dict(method=label,checkpoint=key,validation_mse=candidate["validation_mse"],
                       **training_counts(key,candidate),
                       replay_ms_p50=np.median([r["ms"] for r in rows]),inference_vram_mib=max(r["vram_mib"] for r in rows)))
    write("models.csv",details)
    motion=read(HERE/"geometry-test.json");write("motion-frames.csv",motion)
    geo=[]
    for section in ("all","ordinary","turn"):
        for m in ("gyro","oldS","oldC","S","C"):
            r=[x for x in motion if x["method"]==m and (section=="all" or x["kind"]==section)]
            geo.append(dict(section=section,method=m,**{k:np.sqrt(np.mean([x[k]**2 for x in r])) for k in ("pos_mm","angle_deg","px384")}))
    write("geometry.csv",geo)
    print(len(details),"main pipelines",len(frames),"measurements",len(comparisons),"contrasts")
if __name__=="__main__":summarize()

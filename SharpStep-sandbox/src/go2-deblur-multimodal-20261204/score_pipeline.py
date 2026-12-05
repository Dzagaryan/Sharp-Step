"""Score actual causal replay on each held-out recording, including same-weight interventions."""
from concurrent.futures import ThreadPoolExecutor
import gc
import time
import numpy as np
import torch
from data import HERE,STORE,read,dump
from clearance import pixels
from pipeline import Pipeline,Recording
from author_scores import score
from trajectory import metrics

SCORES=HERE/"scores"
def variants(selection):
    for label,key in selection["main"].items():
        yield label,key,None,True,None
    for label,key in selection["main"].items():
        kind,arm,width=selection["candidates"][key]["config"]
        if arm!=4:continue
        if kind.startswith("end"):
            yield label+"-noC",key,None,False,None
        else:
            for pc,dc in ((False,False),(False,True),(True,False)):
                yield f"{label}-P{int(pc)}D{int(dc)}",key,pc,dc,None
    for which in ("truth","oldS","oldC","gyro"):
        yield "SharpStep-"+which,selection["own"],None,True,which
    other=next(k for k in selection["candidates"] if k.startswith("end") and k!=selection["end"])
    yield "EndToEnd-other",other,None,True,None

def evaluate(name,key,pc,dc,diagnostic,rows):
    dest=SCORES/(name+".json")
    if dest.exists():return
    p=Pipeline(key)
    results=[]
    with ThreadPoolExecutor(4) as pool:
        for r in rows:
            loc=pixels(r);d=STORE/r["key"]
            x=np.load(loc/"raw.npy",mmap_mode="r");y=np.load(loc/"sharp.npy",mmap_mode="r")
            from pathlib import Path
            motion=Path(r["motion"])
            rec=Recording(motion,motion.parents[1]/"wire.json",p.arm==4) if p.arm>=2 else None
            diag={"truth":"truth","oldS":"S_joint","oldC":"C_joint","gyro":"gyro"}
            if diagnostic:
                with np.load(d/"features.npz") as f:guide=f[diag[diagnostic]]
            jobs=[]
            for j,i in enumerate(r["ids"]):
                img=x[j];center=(i+.5)/30
                torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                out,_=p.restore(img,rec,center,command_pose=pc,direct=dc,
                                diagnostic_pose=guide[j] if diagnostic else None)
                torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
                meta=dict(key=r["key"],kind=r["kind"],family=r["family"],frame=i,
                          ms=ms,vram_mib=torch.cuda.max_memory_allocated()/2**20)
                jobs.append((meta,pool.submit(score,out,y[j])))
            results.extend(dict(meta,**work.result()) for meta,work in jobs)
    assert len(results)==sum(len(r["ids"]) for r in rows)
    dump(dest,dict(name=name,model=key,pred_command=pc,direct=dc,diagnostic=diagnostic,records=results))
    print(name,len(results),flush=True)
    del p;gc.collect();torch.cuda.empty_cache()

def geometry_rows(rows):
    results=[];raw=[]
    for r in rows:
        loc=STORE/r["key"]
        with np.load(loc/"features.npz") as f,np.load(loc/"predictions.npz") as q:
            est={"gyro":f["gyro"],"oldS":f["S_joint"],"oldC":f["C_joint"],"S":q["S"],"C":q["C"]}
            for name,pose in est.items():
                for j,i in enumerate(r["ids"]):
                    m=metrics(pose[j:j+1],f["truth"][j:j+1]);m["px384"]=m["px192"]*2
                    results.append(dict(key=r["key"],kind=r["kind"],family=r["family"],frame=i,method=name,**m))
        x=np.load(pixels(r)/"raw.npy",mmap_mode="r");y=np.load(pixels(r)/"sharp.npy",mmap_mode="r")
        raw.extend(dict(key=r["key"],kind=r["kind"],family=r["family"],frame=i,**score(x[j],y[j])) for j,i in enumerate(r["ids"]))
    dump(HERE/"geometry-test.json",results);dump(SCORES/"raw.json",dict(records=raw))

if __name__=="__main__":
    import sys
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=True
    selection=read(HERE/"selection.json")
    assert len(read(HERE/"replay-test.json"))==24
    rows=[r for r in read(HERE/"routes.json") if r["split"]=="test"];SCORES.mkdir(exist_ok=True)
    for args in variants(selection):
        if len(sys.argv)==1 or args[0] in sys.argv[1:]:evaluate(*args,rows)
    if not (HERE/"geometry-test.json").exists():geometry_rows(rows)

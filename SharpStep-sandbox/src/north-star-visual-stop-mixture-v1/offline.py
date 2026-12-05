"""Fixed replay and perturbation controls. Never supply GT to a detector."""
from pathlib import Path
import json
import time
import cv2
import numpy as np
from mixture import MixtureDetector,OLD,detect
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
write=lambda p,x:p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
cv2.setNumThreads(1)

def stream(frames,law):
    estimator=MixtureDetector();record=[];ms=[]
    for i,frame in enumerate(frames):
        tick=time.perf_counter_ns()
        out=estimator(frame) if law=="mixture" else detect(frame)
        ms.append((time.perf_counter_ns()-tick)/1e6);record.append(out)
    return record,ms

def transformed(frames,kind):
    for i,rgb in enumerate(frames):
        if kind=="brightness":
            gain=(.60,1.18)[(i//12)%2]
            result=np.clip(np.rint(rgb*gain),0,255).astype("u1")
        elif kind=="defocus":
            result=cv2.GaussianBlur(rgb,(25,25),4)
        else:
            result=rgb.copy()
            if kind=="unseen" and (i//12)%2:
                mono=cv2.cvtColor(result,cv2.COLOR_RGB2GRAY);result[:]=mono[:,:,None]
            if i>=5:result[8:56,8:72]=[215,23,23]
        yield result

def audit():
    times={"standard":[],"mixture":[]};rows=[];controls=[]
    for q in sorted((OLD/"cases").glob("*/finished.txt")):
        case=q.parent;clip,arm=case.name.rsplit("-",1);cam=read(case/"vision/camera.json");w=read(case/"vision/lamp-optics.json")
        with np.load(case/"vision/camera.npz") as f:frames=f["enhanced_rgb"];assert len(frames)==102
        a,ms_a=stream(frames,"standard");b,ms_b=stream(frames,"mixture")
        times["standard"].extend(ms_a);times["mixture"].extend(ms_b)
        assert [x["decision"] for x in a]==[r["decision"] for r in cam["frames"]]
        def measures(out):
            flag=[v["decision"]=="stop" for v in out]
            first=next((i for i,hit in enumerate(flag) if hit),None)
            false=[i for i,hit in enumerate(flag) if hit and not w["frames"][i]["visible_stop_subframes"]]
            return dict(first_frame=first,center_s=None if first is None else cam["frames"][first]["center_s"],
                        complete_native_s=None if first is None else cam["frames"][first]["complete_native_s"],false_frames=false,miss=(first is None and arm!="go"))
        ma,mb=measures(a),measures(b)
        rows.append(dict(case=case.name,clip=clip,arm=arm,baseline=ma,mixture=mb,
                         frames_41_43=[dict(frame=i,baseline=a[i]["decision"],mixture=b[i]) for i in (41,42,43)]))
        if arm=="go":
            for kind in ("brightness","outside_red","defocus","unseen"):
                ca,st=stream(transformed(frames,kind),"standard");cb,mt=stream(transformed(frames,kind),"mixture")
                controls.append(dict(clip=clip,kind=kind,processed=len(cb),false_standard=sum(v["decision"]=="stop" for v in ca),false_mixture=sum(v["decision"]=="stop" for v in cb),
                              lost_unknown_count=sum(v["decision"]=="unknown" for j,v in enumerate(cb) if kind=="unseen" and j//12%2),
                              lost_total=sum(j//12%2 for j in range(len(cb))) if kind=="unseen" else 0))
    firsts=[]
    for s in range(1,4):
        take=[r for r in rows if r["clip"]==f"stop-{s:02d}" and r["arm"]!="go"]
        ix=[r["mixture"]["first_frame"] for r in take];assert len(set(ix))==1
        std=take[0]["baseline"];mix=take[0]["mixture"]
        firsts.append(dict(clip=take[0]["clip"],standard=std["first_frame"],mixture=ix[0],frames_saved=None if ix[0] is None else std["first_frame"]-ix[0],
                          center_advance_ms=None if ix[0] is None else 1000*(std["center_s"]-mix["center_s"]),
                          native_completion_advance_ms=None if ix[0] is None else 1000*(std["complete_native_s"]-mix["complete_native_s"])))
    # A previously unseen red sign, a blank scene, and an isolated red object cannot establish GO.
    pure=np.zeros((216,384,3),np.uint8);pure[70:130,130:210]=[215,23,23]
    cold=[x["decision"] for x in stream([pure]*3,"mixture")[0]];assert cold==["unknown"]*3
    stats={k:dict(p50_ms=float(np.median(x)),p95_ms=float(np.quantile(x,.95,method="inverted_cdf")),count=len(x)) for k,x in times.items()}
    gate=not any(r["mixture"]["false_frames"] or r["mixture"]["miss"] for r in rows) and all(not r["false_mixture"] and r["lost_unknown_count"]==r["lost_total"] for r in controls) and all(x["frames_saved"]>=0 for x in firsts) and firsts[-1]["frames_saved"]==0 and any(x["frames_saved"]>=1 for x in firsts[:2]) and stats["mixture"]["p95_ms"]<=1000/30
    write(ROOT/"offline-results.json",dict(cases=rows,perturbed_GO=controls,cold_unseen=cold,independent_old_seeds=firsts,timing=stats,gate=bool(gate)))
    print("Offline gate",gate,firsts,stats,flush=True)
if __name__=="__main__":audit()

"""Known physical byte provenance, mismatch sensitivity and pre-existing clock importer."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, os, sys, tarfile
import cv2
import numpy as np
from field_contract import digest,validate_pixels
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
PROJECT=BASE.parents[1]
sys.path.insert(0,str(BASE/"physical-task-audit"))
from sensors import CACHE,read
sys.path.insert(0,str(PROJECT))
import import_camera_trace as trace

def qv(a):
    return np.quantile(np.asarray(a),(.1,.5,.9)).tolist()

def losses(a,b):
    # Mean across all channels and pixels, separately per physical frame.
    return np.mean(np.square(a-b),axis=(1,2,3),dtype=np.float64)

def psnr(a):
    return -10*np.log10(np.maximum(np.asarray(a),1e-18))

def windows():
    root=BASE/"odometry-restoration/physical-burst"
    plans=json.loads((root/"design.json").read_text())
    curve=np.arange(256,dtype="f4")/255
    curve=np.where(curve<=.04045,curve/12.92,((curve+.055)/1.055)**2.4)
    output={}
    provenance=[]
    for ride,rows in plans.items():
        errors=defaultdict(list);time=defaultdict(list);byblock=defaultdict(lambda:defaultdict(list))
        for w in rows:
            path=root/"obs"/ride/f"{w['block']}-{w['window']}.npz"
            with np.load(path) as z:
                codes=z["rgb"];image=curve[codes];t=z["ts"];ids=z["ids"]
            np.testing.assert_array_equal(ids,np.concatenate(w["packets"]))
            np.testing.assert_allclose(t,np.concatenate(w["stamps"]),rtol=0,atol=1e-8)
            assert np.all(np.diff(ids)==1) and np.all(np.diff(t)>0)
            provenance.append(dict(file=str(path.relative_to(PROJECT)),sha256=digest(path.read_bytes()),
                                   ride=ride,block=w["block"],window=w["window"],first_id=int(ids[0]),last_id=int(ids[-1])))
            keep=np.arange(2,len(image)-2);center=image[keep]
            for lag in (-2,-1,1,2):
                key=f"lag {lag:+d}"
                e=losses(center,image[keep+lag])
                errors[key].extend(e);byblock[key][w['block']].extend(e)
                time[key].extend((t[keep+lag]-t[keep])*1000)
            hist=np.stack([np.bincount(v.reshape(-1),minlength=256) for v in codes[2:-2]])
            for k in (-5,-2,-1,-.5,.5,1,2,5):
                key=f"scale {k:+g}%"
                err=np.square(curve-np.clip(curve*(1+k/100),0,1))
                e=hist@err / hist.sum(1)
                errors[key].extend(e);byblock[key][w['block']].extend(e)
        print(ride,len(rows),"physical windows",flush=True)
        output[ride]={key:dict(n=len(v),mse_pooled=float(np.mean(v)),psnr_pooled=float(psnr(np.mean(v))),
                               per_frame_psnr_q10_median_q90=qv(psnr(v)),time_ms_q10_median_q90=qv(time[key]) if time[key] else None,
                               block_psnr={str(k):float(psnr(np.mean(vals))) for k,vals in byblock[key].items()}) for key,v in errors.items()}
    return output,provenance

def reject_jpegs():
    folds=json.loads((BASE/"camera-domain-training/folds.json").read_text());out=[]
    for fold in folds.values():
        for mission in sorted(fold):
            attrs,cam=read(CACHE/mission,"hdr_front",["timestamp","sequence_id"])
            with tarfile.open(CACHE/mission/"hdr_frames.tar") as arch:
                # A physically recorded source; retain the exact SHA rather than any synthetic expansion.
                i=250;blob=arch.extractfile(f"hdr_front/{i:06d}.jpeg").read()
            raw=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_UNCHANGED)
            assert blob[:3]==b'\xff\xd8\xff' and raw.shape==(1280,1920,3)
            try:
                validate_pixels(raw,"RGGB",8)
            except ValueError as exc:
                why=str(exc)
            else:
                raise AssertionError("an ISP colour image passed the photosite check")
            out.append(dict(mission=mission,index=i,recorded_id=int(cam["sequence_id"][i]),timestamp=float(cam["timestamp"][i]),
                            sensor=attrs.get("camera_info",{}).get("distortion_model"),sha256=digest(blob),
                            bytes=len(blob),shape=raw.shape,dtype=str(raw.dtype),rejection=why))
    return out

def clocks():
    work=PROJECT/"runs/camera-trace-dryrun-v1"
    plan=trace.read_plan(work/"pilot_plan.json")
    methods={run:met for block in plan["matches"] for met,run in block["runs"].items()}
    requests=trace.requests_by_slot(work/"requests.jsonl",methods,plan["settings"])
    e=trace.edge_records(work/"edges.jsonl",requests)
    im=trace.frames_by_id(work/"image_index.jsonl",methods)
    joined=sum((run,m["exposure_fall"][1]) in im for (run,_),m in e.items() if "exposure_fall" in m)
    good=trace.calibrate_clock(work/"sync.jsonl",.25)
    try:trace.calibrate_clock(work/"misaligned_sync.jsonl",.25)
    except ValueError as exc:bad=str(exc)
    else:raise AssertionError("misaligned clock accepted")
    return dict(source="software regression fixture",complete_edge_image_joins=joined,slots=len(requests),
                valid_affine_clock=good.audit,wrong_clock_rejected=bad)

if __name__=="__main__":
    cv2.setNumThreads(1)
    results,inputs=windows()
    out=dict(octosense=results,inputs=inputs,grandtour=reject_jpegs(),software_trace=clocks())
    (HERE/"check.json").write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

"""Paired, causal full-frame comparison with the existing author checkpoints."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.stats import t
from skimage.metrics import structural_similarity

HERE=Path(__file__).resolve().parent
FRESH=HERE.parent/"rgb-confirm"
RUNS=HERE.parents[1]
PUB=RUNS/"go2-published-baselines.uqFOEQkd"
sys.path[:0]=[str(PUB),str(RUNS.parent)]
from published import DeepGyro,gyro_maps

FILES={"blind":"DeepBlind.hdf5","gyro":"DeepGyro.hdf5","adapted":"DeepGyro-Go2.pt"}


def read(path):
    return json.loads(path.read_text())


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False)+"\n")
    tmp.replace(path)


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def models(names):
    hashes=read(PUB/"comparisons.json")["provenance"]["weights_sha256"]
    result={}
    for name in names:
        file=FILES[name]
        assert digest(PUB/file)==hashes[file]
        net=DeepGyro(PUB/("DeepBlind.hdf5" if name=="blind" else "DeepGyro.hdf5"))
        if name=="adapted":
            net.load_state_dict(torch.load(PUB/file,map_location="cpu",weights_only=False)["model"])
        result[name]=net.to("cpu",memory_format=torch.channels_last).eval()
    return result


def calibration(clip,ids):
    with np.load(FRESH/"motion"/f"{clip}.npz") as z:
        ts=z["time_s"][::20]
        omega=z["imu"][::20,:3][:,[1,2,0]]*np.array([-1.,-1.,1.])
        centers=z["reference_s"][ids]
    # The legacy helper requires at least two interpolation samples. An initial
    # synthetic support holds the first *received* angular rate backwards in time.
    ready=centers+.01
    n=np.searchsorted(ts+.020,ready+1e-10,side="right")
    assert np.all(n>=1)
    record=dict(reference_s=centers,gs_ready=ready,live_measured=np.r_[ts[0]-.1,ts],
                live_delivered=np.r_[ts[0]+.020,ts+.020],live_imu=np.vstack([omega[0],omega]))
    fields=gyro_maps(record,"live","gs",(.020,0),(216,384))
    assert fields.shape==(len(ids),2,216,384) and fields.dtype==np.uint8
    return fields,n


def rgb_metrics(img,ref):
    sq=(img.astype("f8")-ref)**2
    def db(x):
        return float(10*np.log10(255**2/max(x.mean(),.25/x.size)))
    return dict(psnr=db(sq),crop8=db(sq[8:-8,8:-8]),ssim=float(structural_similarity(img,ref,channel_axis=2,data_range=255)),
                sse=float(sq.sum()),n=sq.size)


@torch.inference_mode()
def run(names,clips,threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    output=HERE/"records"
    output.mkdir(exist_ok=True)
    nets=models(names)
    design=read(FRESH/"design.json")
    ids=design["frame_ids"]
    bad=read(FRESH/"clearance-repair"/"affected.json")
    for clip in clips:
        todo=[name for name in names if not (output/f"{name}-{clip}.json").is_file()]
        if not todo:
            continue
        root=FRESH/"clearance-repair" if clip in bad else FRESH
        archive={(r["i"],r["noisy"]):r for r in read(root/"scores"/f"{clip}.json")}
        with np.load(root/"frames"/f"{clip}.npz") as z:
            idx={int(f):j for j,f in enumerate(z["frame_id"])}
            take=[idx[f] for f in ids]
            clean,noisy,refs=(z[k][take] for k in ("raw","raw_noisy","sharp"))
        guides,counts=calibration(clip,ids)
        tables={name:[] for name in todo}
        for j,i in enumerate(ids):
            channels=torch.from_numpy(guides[j].copy()).unsqueeze(0).float()/255
            for mode,img in enumerate([clean[j],noisy[j]]):
                record=archive[i,bool(mode)]["metrics"]
                assert abs(record["raw"]["sse"]-rgb_metrics(img,refs[j])["sse"])<1e-6
                rgb=torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float()/255
                for name in todo:
                    started=perf_counter()
                    x=rgb if name=="blind" else torch.cat([rgb,channels],dim=1)
                    y=nets[name](x.contiguous(memory_format=torch.channels_last))[0]
                    pred=y.permute(1,2,0).numpy()
                    est=np.rint(255*np.clip(pred,0,1)).astype("u1")
                    elapsed=(perf_counter()-started)*1000
                    assert np.isfinite(pred).all() and est.shape==img.shape
                    tables[name].append(dict(frame=i,noisy=bool(mode),samples=int(counts[j]),service_ms=elapsed,
                                             **rgb_metrics(est,refs[j])))
        for name,rows in tables.items():
            save(output/f"{name}-{clip}.json",dict(clip=clip,threads=threads,affinity=sorted(os.sched_getaffinity(0)),rows=rows))
        print("scored",clip,todo,flush=True)


def summarize():
    all_scores={}
    bad=read(FRESH/"clearance-repair"/"affected.json")
    for spec in read(FRESH/"design.json")["clips"]:
        clip=spec["clip_id"]
        root=FRESH/"clearance-repair" if clip in bad else FRESH
        archive=read(root/"scores"/f"{clip}.json")
        for noisy in (False,True):
            rows=[r for r in archive if r["noisy"]==noisy]
            records={name:[r["metrics"][old] for r in rows] for name,old in
                     (("raw","raw"),("photon","photon"),("local_blind","blind_aware" if noisy else "blind"),
                      ("S","s_aware_gate4" if noisy else "s_gate4"),("C","c_aware" if noisy else "c"))}
            for name in FILES:
                records[name]=[r for r in read(HERE/"records"/f"{name}-{clip}.json")["rows"] if r["noisy"]==noisy]
                assert [r["frame"] for r in records[name]]==[r["i"] for r in rows]
            values={}
            for k,rr in records.items():
                d={m:float(np.mean([r[m] for r in rr])) for m in ("psnr","crop8","ssim")}
                d["pooled_psnr"]=float(10*np.log10(255**2*sum(s["n"] for s in rr)/sum(s["sse"] for s in rr)))
                if k in FILES:
                    d["service_median_ms"]=float(np.median([r["service_ms"] for r in rr]))
                values[k]=d
            all_scores.setdefault(str(noisy),{})[clip]=values
    contrasts={}
    for mode,groups in all_scores.items():
        contrasts[mode]={}
        for arm in ("raw","photon","local_blind","S","C"):
            for name in FILES:
                contrast={}
                for m in ("psnr","pooled_psnr","crop8","ssim"):
                    x=np.array([[v[arm][m],v[name][m]] for v in groups.values()])
                    d=x[:,0]-x[:,1]
                    h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
                    contrast[m]=dict(left=x[:,0].mean(),right=x[:,1].mean(),delta=d.mean(),ci95=[d.mean()-h,d.mean()+h])
                contrasts[mode][arm+"-"+name]=contrast
    save(HERE/"results.json",dict(by_route=all_scores,contrasts=contrasts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["infer","summarize"])
    p.add_argument("--models",nargs="+",choices=list(FILES),default=list(FILES))
    p.add_argument("--clips",nargs="+",default=[f"{i:02}" for i in range(1,16)])
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if a.phase=="infer":
        run(a.models,a.clips,a.threads)
    else:
        summarize()

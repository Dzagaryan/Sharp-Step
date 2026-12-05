"""Interleaved single-core clock without diagnostics or track/PSNR work in the measured path."""
import argparse
import hashlib
import itertools
import json
import os
from time import perf_counter_ns,thread_time_ns
import cv2
import numpy as np

from run import HERE,Profile,StreamPredictor,choose_ms,rectify,restore
from summary import interval

PROFILES=[(200,200,200,0,0),(10,200,200,0,0),(200,20,200,0,0),(200,200,10,0,0),
          (50,50,50,0,0),(10,20,10,20,1)]


def observe(pred,mode,profile,t,data,k,adaptive):
    prestart=perf_counter_ns()
    pre=pred.batch("B" if mode=="V" else mode,[t-1/30],[t],profile)[0][0]
    exp=choose_ms(pre) if adaptive else 20
    pre_ms=(perf_counter_ns()-prestart)/1e6
    closed=t+(8+exp)/2000
    raw=data["raw"+str(exp)][k]
    cpu=thread_time_ns()
    begin=perf_counter_ns()
    twist,ready,timeout=pred.batch(mode,[closed],[t],profile)
    geom,dx,dy=rectify(raw,twist[0]); encoded=restore(geom,dx,dy,exp).tobytes()
    work=(perf_counter_ns()-begin)/1e6; thread=(thread_time_ns()-cpu)/1e6
    wait=max(0.,1000*(ready[0]-closed))
    return encoded,[int(data["frame_id"][k]),exp,pre_ms,work,thread,wait,(8+exp)/2+wait+work]


def main(cpu):
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    orders=list(itertools.permutations("ABV"))
    out=HERE/"timing";out.mkdir(exist_ok=True)
    # Permute profiles within each route to reduce the association between profile and CPU state.
    scores={}
    for route in range(51,61):
        pred=StreamPredictor(route)
        with np.load(HERE/"acquisitions"/f"{route}.npz") as z:
            data={k:z[k] for k in ("time","frame_id","raw20","raw8")}
        for q in np.random.default_rng(496+route).permutation(len(PROFILES)):
            rates=PROFILES[q];profile=Profile(*rates)
            suffix="-".join(map(str,rates[:3]))+f"_d{rates[3]}_p{rates[4]}"
            for adaptive in (False,True):
                policy="adaptive" if adaptive else "fixed"
                tag=policy+"_"+suffix
                rows={m:[] for m in "ABV"}
                for m in "ABV":
                    for k in (0,1,2):observe(pred,m,profile,data['time'][k],data,k,adaptive)
                for rep in range(3):
                    streams={m:hashlib.sha256() for m in "ABV"}
                    for k,t in enumerate(data["time"]):
                        for m in orders[(k+rep*2+route)%len(orders)]:
                            enc,row=observe(pred,m,profile,t,data,k,adaptive)
                            rows[m].append([rep,*row])
                            streams[m].update(enc)
                    for m,digest in streams.items():
                        main_tag=m+"_"+policy+"_"+("200-200-200_d0_p0" if m=="A" else suffix)
                        primary=json.loads((HERE/"scores"/str(route)/(main_tag+".json")).read_text())
                        assert digest.hexdigest()==primary["output_sha256"], (route,tag,m,rep)
                fn=out/(f"{route}_"+tag+".json")
                fn.write_text(json.dumps(dict(columns=["repeat","frame_id","exposure_ms","pre_ms","post_ms","post_thread_ms","wait_ms","total_to_rgb_ms"],rows=rows),separators=(",",":"))+"\n")
                scores.setdefault(tag,[]).append({m:np.quantile(np.array(ar)[:,3:],.95,axis=0).tolist() for m,ar in rows.items()})
        print(route,flush=True)
    def metric(matrix,k):
        return interval([r[k] for r in matrix])
    final={}
    for tag,items in scores.items():
        digits=["pre_ms","post_ms","post_thread_ms","wait_ms","total_to_rgb_ms"]
        final[tag]={"arm":{m:{key:metric([r[m] for r in items],k) for k,key in enumerate(digits)} for m in "ABV"},
                    "gain_A":{m:interval([r[m][-1]-r["A"][-1] for r in items]) for m in "BV"}}
    (HERE/"timing.json").write_text(json.dumps(dict(cpu=cpu,repeats=3,routes=10,variants=final),indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--cpu",type=int,default=19);main(parser.parse_args().cpu)

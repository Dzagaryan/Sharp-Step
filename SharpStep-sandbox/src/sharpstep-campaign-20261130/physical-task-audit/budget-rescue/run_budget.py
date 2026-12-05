"""Measure each scheduled JPEG-to-pose path three times after warm-up, with one CPU thread."""
import gc
import json
from pathlib import Path
import sys
import tarfile
import time

import cv2
import numpy as np

import fast
from correct_axes import CheckedReference
from sensors import CACHE, MISSIONS, SPEC

HERE=Path(__file__).resolve().parent
ARMS=("base","direct","orb300","orb700")


def timed(fn,*args):
    t=time.perf_counter_ns()
    value=fn(*args)
    return value,(time.perf_counter_ns()-t)/1e6


def source(jpegs,ref,order,descriptors):
    k,d=ref.k,ref.d
    prior={}
    prep={}
    t=time.perf_counter_ns()
    first=fast.decode(jpegs[0])
    start=fast.corners(first,300)
    old=start.copy()
    t0=(time.perf_counter_ns()-t)/1e6
    for name in order:
        if name=="direct":
            prior[name],prep[name]=timed(fast.direct_prior,first)
        elif name.startswith("orb"):
            prior[name],prep[name]=timed(descriptors[name].prepare,first)
    a=first
    previous=[]
    for buf in jpegs[1:3]:
        t=time.perf_counter_ns()
        b=fast.decode(buf)
        start,old=fast.track(a,b,start,old)
        a=b
        previous.append((time.perf_counter_ns()-t)/1e6)
    t=time.perf_counter_ns()
    last=fast.decode(jpegs[-1])
    decode_end=(time.perf_counter_ns()-t)/1e6
    final0,final1=fast.track(a,last,start,old)
    track_end=(time.perf_counter_ns()-t)/1e6
    base=fast.endpoint(final0,final1,k,d)
    base_ms=(time.perf_counter_ns()-t)/1e6
    answers={"base":base}
    extra={"base":0.}
    for name in order:
        if name=="base":
            continue
        if base is not None:
            answers[name],extra[name]=base,0.
        elif name=="direct":
            answers[name],extra[name]=timed(fast.direct,prior[name],last,k,d)
        else:
            answers[name],extra[name]=timed(descriptors[name].solve,prior[name],last,k,d)
    return dict(pose=answers,initial_common=t0,initial_optional=prep,past_ms=previous,final_decode=decode_end,
                final_track_end=track_end,final_base=base_ms,extras=extra,
                total={k:base_ms+v for k,v in extra.items()})


def measure(stage,tag):
    cv2.setNumThreads(1)
    gc.disable()
    arms=ARMS
    if stage=="confirm":
        frozen=json.loads((HERE/"selected.json").read_text())
        arms=("base","direct",frozen["which"])
    descriptors={a:fast.Descriptors(int(a[3:])) for a in arms if a.startswith("orb")}
    ref=CheckedReference(tag)
    starts=range(100,700,10) if stage=="dev" else range(105,701,10)
    dest=HERE/stage
    dest.mkdir(exist_ok=True)
    rows=[]
    with tarfile.open(CACHE/tag/"hdr_frames.tar") as archive:
        def packed(i):
            return [np.frombuffer(archive.extractfile(f"hdr_front/{j:06d}.jpeg").read(),"u1") for j in range(i,i+4)]
        # Warm up on the first intended set only. The warm-up produces no scored data.
        source(packed(starts[0]),ref,arms,descriptors)
        for i in starts:
            ids=np.arange(i,i+4)
            r=ref.window(ids)
            if not r["eligible"]:
                rows.append(dict(start=i,eligible=False,reason=r["reason"]));continue
            jpegs=packed(i)
            reps=[]
            for j in range(3):
                roll=(j+i//10)%len(arms)
                ordered=arms[roll:]+arms[:roll]
                reps.append(source(jpegs,ref,ordered,descriptors))
            for sample in reps[1:]:
                assert sample["pose"]==reps[0]["pose"]
            rows.append(dict(start=i,eligible=True,ref=r["pose"],angle=r["angle_deg"],pose=reps[0]["pose"],
                             times=[{k:v for k,v in rep.items() if k!="pose"} for rep in reps]))
    (dest/(tag+".json")).write_text(json.dumps(rows,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    measure(sys.argv[1],sys.argv[2])


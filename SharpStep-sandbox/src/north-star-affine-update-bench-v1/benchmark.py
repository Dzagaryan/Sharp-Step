"""Wall and process-clock measurements, with correctness hashes made outside timed calls."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from data import Stock, dataset, write
from fast_tracker import PointTracker

def utc():
    return datetime.now(timezone.utc).isoformat()

def one(video, mode, budget, singleton):
    threads=budget if mode=='original_cvN' else 1
    cv2.setNumThreads(threads)
    assert cv2.getNumThreads()==threads
    query=video['xy'][:1] if singleton else video['xy']
    rgb=video['rgb']
    start=time.monotonic_ns()
    initial=cv2.cvtColor(rgb[0],cv2.COLOR_RGB2GRAY)
    build=time.monotonic_ns()
    if mode=='batched':
        tracker=PointTracker(initial,query,workers=budget)
    else:
        tracker=Stock.PointTracker(initial,query)
    ready=time.monotonic_ns()
    rows=[]
    digest=hashlib.sha256()
    for frame in rgb[1:]:
        start_cpu=time.process_time_ns()
        before=time.monotonic_ns()
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        begin=time.monotonic_ns()
        outputs=tracker.advance(gray)
        end=time.monotonic_ns()
        cpu=time.process_time_ns()-start_cpu
        rows.append([end-begin,end-before,cpu,int(outputs[1].sum())])
        for field in (*outputs,tracker.linear):
            digest.update(field.tobytes())
    close_begin=time.monotonic_ns()
    if mode=='batched':
        tracker.close()
    close_end=time.monotonic_ns()
    return dict(n=len(query),hash=digest.hexdigest(),init_ns=ready-build,
                rgb_init_ns=ready-start,close_ns=close_end-close_begin,
                frames=rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('budget',type=int)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    budget=args.budget
    allowed=sorted(os.sched_getaffinity(0))
    assert len(allowed)==budget
    cv2.setNumThreads(1)
    videos=dataset()
    modes=['original_cv1']+(['original_cvN'] if budget>1 else [])+['batched']
    rng=np.random.default_rng(261126723)
    hashes={}
    for singleton in (False,True):
        for mode in modes:
            one(videos[0],mode,budget,singleton)
    result=dict(start_utc=utc(),host=platform.node(),affinity=allowed,cv2=cv2.__version__,
                numpy=np.__version__,pid=os.getpid(),budget=budget,modes=modes,
                frame_columns=['update_ns','rgb_to_xy_ns','rgb_to_xy_process_ns','valid'],rows=[])
    for p in range(3):
        order=rng.permutation(len(videos))
        for i,vid in enumerate(order):
            video=videos[vid]
            for singleton in (False,True):
                k=(i+p+int(singleton))%len(modes)
                for mode in modes[k:]+modes[:k]:
                    row=one(video,mode,budget,singleton)
                    row.update(clip=video['clip'],arm=video['arm'],mode=mode,pass_id=p+1,end_utc=utc(),order=i)
                    key=(video['clip'],video['arm'],singleton)
                    assert hashes.setdefault(key,row['hash'])==row['hash'],(key,mode,budget)
                    result['rows'].append(row)
        print('budget',budget,'pass',p+1,utc(),flush=True)
    result['end_utc']=utc()
    write(args.out.resolve(),result)

if __name__=='__main__':
    main()

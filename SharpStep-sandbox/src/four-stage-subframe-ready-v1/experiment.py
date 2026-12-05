"""Causal exposure quadrature compared with the existing six-strip scheduler."""
import argparse
import ctypes
import csv
import json
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'four-stage-row-ready-bench-v1'))
import bench as ref

call=ctypes.CDLL(str(HERE/'partial.so')).partial_rows
P=ctypes.c_void_p
call.argtypes=[ctypes.c_int,P,ctypes.c_int,ctypes.c_int,ctypes.c_int]+[P]*7
call.restype=None
H,W,S=ref.H,ref.W,ref.S


def run_partial(rec,k,lanes,clock):
    stamp=time.monotonic_ns
    cpu0=time.process_time_ns();start=stamp()
    f=ref.Frame(rec,k,None,'row_ready',clock)
    wall=lambda t:start+round((t-f.lock)*1e9)
    f.rngdata,*_=rec.noise.read(k,f.ms)
    ticks=np.searchsorted(rec.t,f.src.ravel()-1.e-11)
    def dose(ids,nt):
        row=np.ascontiguousarray(ids//S,dtype=np.int32)
        pos,rot,boxes=rec.interpolated(nt,f.src.ravel()[ids])
        v=rec.view
        arrays=(v.lens,pos,rot,v.bounds,boxes,v.atlas,f.linear)
        call(len(ids),row.ctypes.data,H,W,v.atlas.shape[1],*[a.ctypes.data for a in arrays])
    def capture(n):
        a,b=rec.noise.ranges[n]
        f.linear[a:b]/=S
        f.finish[n]=stamp()
        f.consume(n)
    # Each tile has exactly one owner, whose queue preserves the order of samples.
    lane_of=(np.arange(H*S)//S//36)%3
    pending=[]
    for nt in sorted(set(ticks.tolist())|set(f.latest)):
        gate=rec.t[nt] if clock=='native' else max(rec.t[nt],rec.host[nt+1])
        ref.wait_until(wall(gate))
        for lane,q in enumerate(lanes):
            ix=np.flatnonzero((ticks==nt)&(lane_of==lane))
            if len(ix):pending.append(q.submit(dose,ix,nt))
            for tile,final_tick in enumerate(f.latest):
                if final_tick==nt and tile%3==lane:pending.append(q.submit(capture,tile))
    for job in pending:job.result()
    raw,white=ref.display(f.adc);end=stamp();total_cpu=(time.process_time_ns()-cpu0)/1e6
    assert ref.digest(f.linear)==f.ev['linear_sha']
    np.testing.assert_array_equal(f.adc,rec.adc[k]);np.testing.assert_array_equal(raw,rec.raw[k])
    assert white==f.ev['white']
    return dict(real_wall_after_row_ms=(end-wall(f.end))/1e6,total_cpu_ms=total_cpu)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    os.sched_setaffinity(0,{28});cv2.setNumThreads(1)
    common=ref.optics.bind_pool([29,30,31])
    lanes=[ref.optics.bind_pool([i]) for i in (29,30,31)]
    ref.converter();rows=[]
    for route in ref.ROUTES[:1] if args.smoke else ref.ROUTES:
        for arm in ref.ARMS[:1] if args.smoke else ref.ARMS:
            rec=ref.Recording(route,arm)
            for clock in ('native','recorded_guard'):
                for rep in range(1 if args.smoke else 2):
                    for n,k in enumerate(ref.IDS[:1] if args.smoke else ref.IDS):
                        for mode in (('row','partial') if (rep+n)%2 else ('partial','row')):
                            if mode=='partial':result=run_partial(rec,k,lanes,clock)
                            else:
                                cpu=time.process_time_ns();start=time.monotonic_ns()
                                f=ref.Frame(rec,k,common,'row_ready',clock)
                                result=f.run(start,cpu)
                            rows.append(dict(route=route,arm=arm,clock=clock,rep=rep,id=k,method=mode,
                                     tail_ms=result['real_wall_after_row_ms'],cpu_ms=result['total_cpu_ms']))
            rec.noise.close()
            print(route,arm,flush=True)
    for q in [common,*lanes]:q.shutdown()
    with (HERE/('smoke.csv' if args.smoke else 'times.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()

"""Replay each moving raw stream and measure the two complete revisions at the RGB consumer."""
from pathlib import Path
import csv
import json
import os
import queue
import sys
import threading
import time
import zlib

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SCENE = HERE.parents[1]
ROOT = SCENE.parent
sys.path.insert(0,str(ROOT/'mosaic-fusion/runtime'))
import camera
from publish import Link

DIS_ESTIMATE = camera.estimate
LEVELS = ((50,20),(1000,8))
BUDGET_NS = 1e9/30


def farneback(pair):
    now, previous, rot = pair
    prior = np.empty((camera.H,camera.W,2),'f4')
    camera.LIB.rotations(*camera.ptr(np.ascontiguousarray(rot),prior))
    warped = camera.smooth(previous,(prior,None))
    flow = cv2.calcOpticalFlowFarneback(now,warped,None,.5,4,15,3,5,1.2,0)
    coords = camera.GRID + flow
    return coords + camera.smooth(prior-camera.GRID,(coords,None))


def inputs():
    events = []
    for i in range(16,31):
        route = f'{i:04}'
        with np.load(ROOT/'cfa-independent/motion'/f'{route}.npz') as ar:
            ts = ar['time_s']
            rx = ar['imu_available_s'] if 'imu_available_s' in ar else ts
            rates = ar['imu'].reshape(-1,6)[:,:3].astype('f8')
        for start in (38,98):
            with np.load(SCENE/'captures'/route/f'{start}.npz') as ar:
                gt = ar['sharp_1']
                panel = ar['ids_1']==5
                for light,ms in LEVELS:
                    c = ar[f'raw_1_{light}']
                    centers = ar['centers']
                    k = max(0,np.searchsorted(rx,centers[0]-.05,'right')-1)
                    for j,t in enumerate(centers):
                        hi = np.searchsorted(rx,t+ms/2000,'right')
                        events.append((route,start,j,light,ms,t,c[j].astype('<u2',copy=False).tobytes(),
                                       list(zip(ts[k:hi],rx[k:hi],rates[k:hi])),gt[j],panel[j]))
                        k = hi
    return events


def replay(mode,iteration,events):
    camera.estimate = DIS_ESTIMATE if mode=='dis' else farneback
    link = Link()
    cam = camera.Camera(max_past=3,workers=4)
    for i in range(4):
        for j in range(7):
            t = (i*7+j)*.005
            cam.push_imu(t,t,(.1,.05,-.2))
        cam.process(events[i][6],i,.005+i*.03,50,20,lambda *unused:None)
    cam.reset()
    ready = queue.SimpleQueue()
    def source():
        for i in range(len(events)):
            due = origin+round(i*BUDGET_NS)
            remain = (due-time.perf_counter_ns())*1e-9
            if remain>0:
                time.sleep(remain)
            ready.put((i,due,time.perf_counter_ns()))
    origin = time.perf_counter_ns()+20_000_000
    feed = threading.Thread(target=source)
    feed.start()
    records = []
    for expected in range(len(events)):
        i,due,birth = ready.get()
        assert i==expected
        route,start,j,l,ms,t,payload,imu,_,_ = events[i]
        if j==0:
            cam.reset()
        for stamp,arrival,omega in imu:
            cam.push_imu(stamp,arrival,omega)
        link.begin(i,birth,1000/30)
        delivered = []
        def send(frame,kind,image):
            assert frame==i
            at,crc = link.send(i,kind,image)
            delivered.append((kind,at,crc,image))
        rr = cam.process(payload,i,t,l,ms,send)
        assert [x[0] for x in delivered]==['base','candidate']
        assert len(delivered)==2 and rr['n_past']==min(j,3)
        records.append((due,birth,delivered))
    feed.join()
    link.close()
    cam.close()

    rows = []
    for i,event in enumerate(events):
        route,start,j,l,ms,t,_,_,gt,panel = event
        due,birth,delivered = records[i]
        limit = birth+BUDGET_NS
        selected = None
        for k in range(i,i-j-1,-1):
            for entry in reversed(records[k][2]):
                if entry[1]<=limit:
                    selected = (k,entry)
                    break
            if selected:
                break
        row = dict(route=route,start=start,frame=j,light=l,ms=ms,producer_jitter_ms=(birth-due)*1e-6,
                   base_ms=(delivered[0][1]-birth)*1e-6,final_ms=(delivered[1][1]-birth)*1e-6,
                   selected=(selected[1][0] if selected else ''),age_frames=(i-selected[0] if selected else ''),
                   full_n=gt.size,panel_n=int(panel.sum())*3)
        cases = dict(base=delivered[0],final=delivered[1])
        if selected:
            cases['used'] = selected[1]
        for name,(_,stamp,crc,image) in cases.items():
            assert zlib.crc32(image)==crc
            error = (image.astype('i4')-gt)**2
            row.update({name+'_full':int(error.sum()),name+'_panel':int(error[panel].sum()),name+'_crc':crc})
        rows.append(row)
    path = HERE/f'{iteration}-{mode}.csv'
    with path.open('w') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(path,flush=True)


if __name__=='__main__':
    os.sched_setaffinity(0,set(range(24,30)))
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    frames = inputs()
    for iteration,modes in enumerate([('dis','farneback'),('farneback','dis')],1):
        for mode in modes:
            if not (HERE/f'{iteration}-{mode}.csv').is_file():
                replay(mode,iteration,frames)

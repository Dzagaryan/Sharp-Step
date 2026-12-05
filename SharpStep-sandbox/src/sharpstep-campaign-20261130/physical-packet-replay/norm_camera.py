"""Decode native input concurrently; consume the freshest already decoded frame at each 30 Hz cut."""
import bisect
import os
import threading
import time
import cv2
import numpy as np
from common import CACHE

def norm_frontend(conn,j,meta,stop,Track,pause_until):
    os.sched_setaffinity(0,{24,25});cv2.setNumThreads(1)
    cam=meta['cam'];t0=cam[j]
    cap=cv2.VideoCapture(str(CACHE/'short/img_left.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES,j-1) and cap.grab()
    track=Track(meta['size'])
    conn.send(('ready',));zero=conn.recv()
    ready=[];entries=[];used=set()
    def decode():
        idx=j
        while cam[idx]-t0<stop+.001:
            due=zero+round((cam[idx]-t0)*1e9)
            pause_until(due);start=time.monotonic_ns();ok,im=cap.read();end=time.monotonic_ns()
            assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==idx+1
            entries.append([idx,im,(end-start)*1e-6,(end-due)*1e-6]);ready.append(end)
            idx+=1
        cap.release()
    camera=threading.Thread(target=decode);camera.start()
    for slot in np.arange(0,stop+.001,1/30):
        wall=zero+round(slot*1e9)
        pause_until(wall)
        pick=bisect.bisect_right(ready,wall)-1
        if pick<0 or pick in used:continue
        idx,im,dec_ms,_=entries[pick];used.add(pick);t=cam[idx]
        start=time.monotonic_ns()
        sm=cv2.resize(im,meta['size'],interpolation=cv2.INTER_AREA)
        gray=cv2.remap(cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY),*meta['maps'],cv2.INTER_LINEAR)
        prep=time.monotonic_ns()
        ident,xy,v,n=track(gray,t,meta['row']);end=time.monotonic_ns()
        conn.send(('frame',idx,float(t),ident,xy,v,n,dec_ms,(prep-start)*1e-6,(end-prep)*1e-6,
                   (end-zero)*1e-6-(t-t0)*1000))
    camera.join()
    for i,(idx,im,duration,age) in enumerate(entries):
        if i not in used:conn.send(('skip',idx,duration,age))
    conn.send(('done',))

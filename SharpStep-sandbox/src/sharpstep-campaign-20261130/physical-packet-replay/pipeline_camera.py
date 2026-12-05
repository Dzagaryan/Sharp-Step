"""A single newest-frame slot between native HEVC decoding and the vision consumer."""
import os
import threading
import time
import cv2
from common import CACHE


def streaming(conn,j,meta,stop,Track,pause_until):
    os.sched_setaffinity(0,{25});cv2.setNumThreads(1)
    cam=meta['cam'];t0=cam[j]
    cap=cv2.VideoCapture(str(CACHE/'short/img_left.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.isOpened() and cap.set(cv2.CAP_PROP_CONVERT_RGB,0)
    assert cap.set(cv2.CAP_PROP_POS_FRAMES,j-1) and cap.grab()
    track=Track(meta['size']);condition=threading.Condition();latest=[None];complete=[False];skipped=[]
    conn.send(('ready',));epoch=conn.recv()
    def decode():
        os.sched_setaffinity(0,{24})
        k=j
        while cam[k]-t0<stop+.001:
            due=epoch+round((cam[k]-t0)*1e9)
            pause_until(due);start=time.monotonic_ns();ok,image=cap.read();end=time.monotonic_ns()
            assert ok and image.ndim==2 and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==k+1
            entry=(k,image,(end-start)*1e-6,(end-due)*1e-6)
            with condition:
                if latest[0] is not None:
                    old=latest[0];skipped.append((old[0],old[2],old[3]))
                latest[0]=entry;condition.notify()
            k+=1
        cap.release()
        with condition:
            complete[0]=True;condition.notify()
    worker=threading.Thread(target=decode);worker.start()
    while True:
        with condition:
            condition.wait_for(lambda:complete[0] or latest[0] is not None)
            if latest[0] is None:break
            k,image,dec,age=latest[0];latest[0]=None
        t=cam[k];start=time.monotonic_ns()
        sm=cv2.resize(image,meta['size'],interpolation=cv2.INTER_AREA)
        gray=cv2.remap(sm,*meta['maps'],cv2.INTER_LINEAR);prep=time.monotonic_ns()
        ident,p,v,n=track(gray,t,meta['row']);end=time.monotonic_ns()
        conn.send(('frame',k,float(t),ident,p,v,n,dec,(prep-start)*1e-6,(end-prep)*1e-6,
                   (end-epoch)*1e-6-(t-t0)*1000))
    worker.join()
    for s in skipped:conn.send(('skip',*s))
    conn.send(('done',))

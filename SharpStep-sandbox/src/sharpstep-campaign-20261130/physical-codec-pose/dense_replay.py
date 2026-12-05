"""Matched older dense CV-FFmpeg front ends. Decode every input of both elementary streams."""
import os,sys,json,time,threading,queue,traceback,zlib,subprocess
from collections import defaultdict
from pathlib import Path
import cv2,numpy as np
import measure_codec as measure
from design_codec import HERE,data,write
from packet_source import mono,tcpu,wait_until
from profile_codec import project
def make_tables():
    for side in ('left','right'):
        dst=HERE/(side+'-packet-sizes.npy')
        if not dst.exists():
            out=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','packet=size','-of','csv=p=0',str(data.CACHE/'long'/f'img_{side}.mp4')])
            np.save(dst,np.array(out.decode().splitlines(),'i4'))

class Dense:
    color=True
    def __init__(self,mode,side,path,clock,ids,end,cal,crop,expand,start_event):
        self.side=side;self.path=path;self.clock=clock;self.ids=ids;self.end=end;self.cal=cal;self.crop=crop
        self.event=start_event;self.first=int(ids[0]);self.key=self.first//250*250;self.q=queue.Queue()
        self.ready=threading.Event();self.fail=None
        self.worker=threading.Thread(target=self.produce,daemon=True);self.worker.start()
    def produce(self):
        try:self.work()
        except BaseException:self.fail=traceback.format_exc();self.ready.set();self.q.put((-1,None))
    def work(self):
        cpu0=tcpu();cap=cv2.VideoCapture(str(self.path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        if not self.color:assert cap.set(cv2.CAP_PROP_CONVERT_RGB,0)
        assert cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES,self.key)
        cost=defaultdict(float);cost['open_cpu_ms']=(tcpu()-cpu0)*1e-6
        sizes=np.load(HERE/(('left','right')[self.side]+'-packet-sizes.npy'),mmap_mode='r')
        selected=set(map(int,self.ids));crc={};out=[];lags=[];ix=list(range(self.key,self.end+1))
        self.ready.set();self.event.wait();cpu0=tcpu()
        for j in ix:
            at=self.epoch+round((self.clock[j]-self.origin)*1e9);wait_until(at)
            if j==self.first:cost['warm_thread_ms']=(tcpu()-cpu0)*1e-6
            t=tcpu();assert cap.grab() and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==j+1
            cost['demux_decode_ms']+=(tcpu()-t)*1e-6
            if j in selected:
                t=tcpu();ok,img=cap.retrieve();assert ok;cost['retrieve_ms']+=(tcpu()-t)*1e-6
                t=tcpu();im=project(img,self.cal,self.crop,self.side)
                if self.color:im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                cost['roi_ms']+=(tcpu()-t)*1e-6;crc[str(j)]=zlib.crc32(im);out.append(j);self.q.put((j,im))
            lags.append((mono()-at)*1e-6)
        cap.release();cost['thread_cpu_ms']=(tcpu()-cpu0)*1e-6
        self.record=dict(access=self.key,first=self.first,last=self.end,offered_bytes=int(sizes[ix].sum()),decoded_bytes=int(sizes[ix].sum()),
            counters=dict(offered=len(ix),warm_bytes=int(sizes[self.key:self.first].sum())),cost=dict(cost),ids=ix,output=out,crc=crc,lag_ms=lags)
    def get(self,j):
        idx,im=self.q.get(timeout=60)
        if self.fail:raise RuntimeError(self.fail)
        assert idx==j
        return im
    def close(self):
        self.worker.join()
        if self.fail:raise RuntimeError(self.fail)
        return self.record

def main(lane,lanes):
    import multiprocessing as mp
    cv2.setNumThreads(1);measure.Channel=Dense
    rows=json.loads((HERE/'design.json').read_text())['new']
    cx,rx=mp.Pipe();sink=mp.get_context('fork').Process(target=measure.receiver,args=(rx,));sink.start();rx.close()
    conds=[('bgr',m) for m in ('raw','post-ready','light')]+[('y',m) for m in ('raw','light')]
    try:
        for k,row in enumerate(rows):
            if k%lanes!=lane:continue
            for rep,m in conds[k%5:]+conds[:k%5]:
                dst=HERE/'results'/('dense-'+rep)/f"{row['b']}-{row['i']}"/(m+'.json')
                if dst.exists():continue
                Dense.color=rep=='bgr';out=measure.run(row,m,cx,False);out['representation']=rep;write(dst,out)
            print(row['b'],row['i'],flush=True)
    finally:cx.send(None);sink.join()
if __name__=='__main__':
    if sys.argv[1]=='index':make_tables()
    else:main(int(sys.argv[1]),int(sys.argv[2]))

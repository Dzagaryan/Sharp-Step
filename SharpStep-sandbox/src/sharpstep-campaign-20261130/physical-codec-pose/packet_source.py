"""Wall-clocked Go2 MP4 input adapter. All decoded paths retain the HEVC reference history."""
import time,threading,queue,zlib,traceback
from collections import defaultdict
import ctypes as c
import numpy as np
from codec import Demux,Decoder,C,P
from y_plane import YProjector
mono=time.monotonic_ns
tcpu=time.thread_time_ns

def wait_until(t):
    delta=(t-mono())*1e-9
    if delta>0:time.sleep(delta)

class Channel:
    def __init__(self,mode,side,path,clock,ids,end,cal,crop,expand,start_event):
        self.mode=mode;self.side=side;self.path=path;self.clock=clock;self.ids=ids
        self.end=end;self.goal={int(j):k for k,j in enumerate(ids)};self.first=int(ids[0]);self.key=self.first//250*250
        self.project=YProjector(cal,crop,side,expand);self.start_event=start_event
        self.ready=threading.Event();self.past=threading.Event();self.q=queue.Queue()
        self.saved=[];self.fail=None;self.crc={};self.stat=defaultdict(float);self.counts=defaultdict(int)
        self.times=[];self.consumed=[];self.output=[];self.all_bytes=0;self.dec_bytes=0
        self.worker=threading.Thread(target=self.produce,daemon=True);self.worker.start()
    def produce(self):
        try:
            self._produce()
        except BaseException:
            self.fail=traceback.format_exc();self.ready.set();self.past.set();self.q.put((-1,None))
    def _produce(self):
        start=tcpu();self.demux=Demux(self.path,self.key);self.dec=Decoder()
        self.stat['open_cpu_ms']=(tcpu()-start)*1e-6
        self.ready.set();self.start_event.wait();cpu0=tcpu()
        s=self.stat;counts=self.counts
        last_decode=self.end if self.side==0 else self.first if self.mode in ('raw','post-buffer') else self.ids[-1]
        for j in range(self.key,self.end+1):
            stamp=self.epoch+round((self.clock[j]-self.origin)*1e9);wait_until(stamp)
            if j==self.first:s['warm_thread_ms']=(tcpu()-cpu0)*1e-6
            t=tcpu();size=self.demux.read(j);self.all_bytes+=size;counts['offered']+=1
            s['demux_ms']+=(tcpu()-t)*1e-6
            if j<self.first:counts['warm_bytes']+=size
            if j<=last_decode:
                t=tcpu();types=self.demux.annex()
                if j==self.key:assert types[-1] in (20,21)
                s['annex_ms']+=(tcpu()-t)*1e-6
                selected=j in self.goal
                t=tcpu();plane=self.dec.consume(self.demux.packet,selected);s['decode_ms']+=(tcpu()-t)*1e-6
                self.consumed.append(j);self.dec_bytes+=size
                if selected:
                    t=tcpu();gray=self.project(plane);s['roi_ms']+=(tcpu()-t)*1e-6
                    self.output.append(j);self.crc[str(j)]=zlib.crc32(gray);self.q.put((j,gray))
            elif self.side==1 and self.mode=='post-buffer' and j<=self.ids[-1]:
                t=tcpu();self.demux.annex();pkt=P(C.av_packet_clone(self.demux.packet))
                assert pkt.value;self.saved.append((j,pkt,size));s['compressed_fifo_ms']+=(tcpu()-t)*1e-6
                counts['buffer_bytes']+=size
            if self.side==1 and j==self.ids[-1]:self.past.set()
            self.times.append((mono()-stamp)*1e-6)
        s['thread_cpu_ms']=(tcpu()-cpu0)*1e-6;self.past.set()
    def get(self,j):
        idx,frame=self.q.get(timeout=60)
        if self.fail:raise RuntimeError(self.fail)
        assert idx==j,(idx,j)
        return frame
    def rehydrate(self):
        self.past.wait()
        if self.fail:raise RuntimeError(self.fail)
        t=tcpu();out={}
        for j,pkt,size in self.saved:
            selected=j in self.goal
            plane=self.dec.consume(pkt,selected);self.consumed.append(j);self.dec_bytes+=size
            if selected:
                gray=self.project(plane);self.output.append(j);self.crc[str(j)]=zlib.crc32(gray)
                out[self.goal[j]*12]=gray
        self.stat['restore_buffer_ms']+=(tcpu()-t)*1e-6
        assert set(out)=={12,24}
        return out
    def close(self):
        self.worker.join()
        if self.fail:raise RuntimeError(self.fail)
        for _,pkt,_ in self.saved:C.av_packet_free(c.byref(pkt))
        self.demux.close();self.dec.close()
        return dict(access=self.key,first=self.first,last=self.end,offered_bytes=self.all_bytes,
                    decoded_bytes=self.dec_bytes,counters=dict(self.counts),cost=dict(self.stat),ids=self.consumed,
                    output=self.output,crc=self.crc,lag_ms=self.times)

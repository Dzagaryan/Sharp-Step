"""FIFO processing of new known-to-be-ready RAW slots, with an independent complete RGB sink."""
from pathlib import Path
import fcntl
import json
import mmap
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
import numpy as np
from peer import RAW,RGB,RECEIVED,START,SIZE,take,send
HERE=Path(__file__).resolve().parent

def connection(kind,shared,arg):
    rx,tx=os.pipe();child0,host1=os.pipe()
    p=subprocess.Popen([sys.executable,str(HERE/'peer.py'),kind,str(child0),str(tx),str(shared),str(arg)],
        pass_fds=(child0,tx,shared),env={**os.environ,'OPENBLAS_NUM_THREADS':'1'})
    os.close(child0);os.close(tx)
    if take(rx,1)!=b'R':raise RuntimeError('peer did not start')
    return rx,host1,p

def clocks(source,name,op,dest,transport='pipe'):
    with np.load(source) as a:
        n=len(a['ids']);ids=a['ids']
    rfd=os.memfd_create('ready-raw');wfd=os.memfd_create('received-rgb')
    os.ftruncate(rfd,n*SIZE*2);os.ftruncate(wfd,n*SIZE*3)
    try:
        with mmap.mmap(rfd,0) as raws,mmap.mmap(wfd,0) as outs:
            notices,trigger,p=connection('source',rfd,source);ack,write,q=connection('shared-sink' if transport=='shared' else 'sink',wfd,n)
            assert fcntl.fcntl(notices,fcntl.F_GETPIPE_SZ)>=n*RAW.size and fcntl.fcntl(ack,fcntl.F_GETPIPE_SZ)>=n*RECEIVED.size
            try:
                rows=[];epoch=time.monotonic_ns()+50_000_000;send(trigger,START.pack(epoch))
                for i in range(n):
                    j,due,ready,t,crc=RAW.unpack(take(notices,RAW.size));began=time.monotonic_ns();assert j==i
                    code=np.frombuffer(raws,dtype='<u2',count=SIZE,offset=i*SIZE*2).reshape(216,384)
                    if zlib.crc32(code)!=crc:raise ValueError('shared published RAW changed')
                    im=op.process(code,float(t),50,20);done=time.monotonic_ns();rgbcrc=zlib.crc32(im)
                    if transport=='shared':outs[i*SIZE*3:(i+1)*SIZE*3]=memoryview(im).cast('B')
                    send(write,RGB.pack(i,due,ready,im.size,rgbcrc))
                    if transport=='pipe':send(write,im)
                    rows.append(dict(i=i,source_frame=int(ids[i]),original_center_s=t,due=due,ready=ready,worker_start=began,
                        computed=done,output_written=time.monotonic_ns(),raw_crc=crc,rgb_crc=rgbcrc))
                    del code
                for i in range(n):
                    j,rx,c=RECEIVED.unpack(take(ack,RECEIVED.size))
                    assert i==j and c==rows[i]['rgb_crc'];rows[i]['received']=rx
                if p.wait()!=0 or q.wait()!=0:raise ValueError('peer failed')
            finally:
                for fd in (notices,trigger,ack,write):os.close(fd)
                for child in (p,q):
                    if child.poll() is None:child.terminate()
            # All packets have reached their independent consumer before optical labels are loaded.
            with np.load(source) as a:ref=a['sharp']
            received=np.frombuffer(outs,'u1').reshape(n,216,384,3)
            black=np.zeros((216,384,3),'u1')
            arrival=np.array([v['received'] for v in rows]);published=np.array([v['ready'] for v in rows])
            def psnr(a,b):
                mse=np.square(a.astype('f4')-b).mean(dtype='f8')
                return float(10*np.log10(255**2/max(mse,1e-10)))
            for j,r in enumerate(rows):
                k=np.searchsorted(arrival,r['due']+round(1e9/30),side='right')-1
                r['active_id']=int(k);r['queue_behind_at_pick']=int(np.searchsorted(published,r['worker_start'],side='right')-j-1)
                r['own_psnr']=psnr(received[j],ref[j]);r['active_psnr']=psnr(received[k] if k>=0 else black,ref[j])
                if k>j:raise ValueError('future frame before this source deadline')
            del received
        res=dict(source=source.stem,transport=transport,variant=name,raw_bytes=SIZE*2,rgb_bytes=SIZE*3,frames=n,
            cpu=sorted(os.sched_getaffinity(0)),source_cpu=18,receiver_cpu=23,load=os.getloadavg(),rows=rows)
        t=dest.with_suffix('.tmp');t.write_text(json.dumps(res,indent=1)+'\n');t.replace(dest)
    finally:
        os.close(rfd);os.close(wfd)

def main():
    sources=['grand-train','native-0002','grand-holdout','native-0003']
    modes=['parent','original','optimized'];cpus=[('1E',22),('1P',10)]
    out=HERE/'records';out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(HERE.parent/'camera-residual-cpu.tar.gz') as a:a.extractall(td,filter='data')
        sys.path.insert(0,td)
        from camera_residual import CameraResidual,configure_cpu
        from camera_residual.operator import parent
        configure_cpu(1)
        for j,s in enumerate(sources):
            p=HERE/'arrays'/(s+'.npz')
            while not p.is_file():time.sleep(1)
            with np.load(p) as a:fold=str(a['profile'])
            for h in range(2):
                quota,c=cpus[(j+h)%2];os.sched_setaffinity(0,{c})
                for k in range(3):
                    tag=modes[(j+h+k)%3];dest=out/f'{s}-{quota}-{tag}.json'
                    if dest.is_file():continue
                    op=parent(fold) if tag=='parent' else CameraResidual(fold,'frozen' if tag=='original' else 'optimized')
                    clocks(p,tag,op,dest);print(s,quota,tag,flush=True)
if __name__=='__main__':main()
